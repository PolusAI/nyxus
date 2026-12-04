#include <cub/cub.cuh>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <builtin_types.h>
#include <iostream>

#include "gpu.h"
#include "../cache.h"

#include "../helpers/timing.h"

namespace NyxusGpu
{
    __global__ void kerImatFromShapeCloud (PixIntens* d_imat, const Pixel2* d_roicloud, size_t cloudlen, size_t imat_w, int extra_inten)
    {
        int tid = threadIdx.x + blockIdx.x * blockSize;

        if (tid >= cloudlen)
            return;

        const Pixel2* p = &d_roicloud[tid];
        size_t x = p->x,
            y = p->y;
        size_t offs = y * imat_w + x;
        d_imat[offs] = 1 /*not using intensity! p->inten*/ + extra_inten;
    }

    __global__ void kerCopyImat (PixIntens* imatD, PixIntens* imatS, size_t roi_w, size_t roi_h)
    {
        int x = threadIdx.x + blockIdx.x * blockDim.x;
        if (x >= roi_w)
            return;

        int y = threadIdx.y + blockIdx.y * blockDim.y;
        if (y >= roi_h)
            return;

        size_t idx = y * roi_w + x;
        imatD[idx] = imatS[idx];
    }

    // One erosion with the 3x3 cross, at the ROI's pixels only (background pixels stay 0). A neighbour
    // outside the bounding box is background, so the ROI erodes from the box's edges as well.
    __global__ void kerErosion2 (PixIntens* d_imat1, PixIntens* d_imat2, size_t roi_w, size_t roi_h, double* d_prereduce, Pixel2* d_cloud, size_t cloud_len)
    {
        int tid = threadIdx.x + blockIdx.x * blockSize;
        if (tid >= cloud_len)
            return;

        Pixel2 * px = & (d_cloud[tid]);
        size_t x = px->x,
            y = px->y;
        size_t i = y * roi_w + x;

        PixIntens minI = d_imat1[i];
        if (minI != 0)
        {
            PixIntens up = y > 0 ? d_imat1[i - roi_w] : 0,
                down = y + 1 < roi_h ? d_imat1[i + roi_w] : 0,
                left = x > 0 ? d_imat1[i - 1] : 0,
                right = x + 1 < roi_w ? d_imat1[i + 1] : 0;
            minI = min (min (minI, up), min (down, min (left, right)));
        }
        d_imat2[i] = minI;

        if (minI != 0)
            d_prereduce[0] = 1.0;  // flag "a pixel is left"
    }

    bool ErosionFeature_calculate_via_gpu (size_t roi_index, size_t roi_w, size_t roi_h, int max_n_erosions, int & fval, GpusideCache & devside)
    {
        // context of ROI #roi_index:
        //
        // proper batch has been sent to gpu-side by this point
        //
        gpureal* state = &devside.gpu_featurestatebuf.devbuffer[roi_index * GpusideState::__COUNT__];
        size_t cloud_len = devside.gpu_roiclouds_2d.ho_lengths[roi_index];
        size_t cloud_offset = devside.gpu_roiclouds_2d.ho_offsets[roi_index];
        Pixel2* d_cloud = &devside.gpu_roiclouds_2d.devbuffer[cloud_offset];
        PixIntens* d_imat1 = devside.dev_imat1,
            * d_imat2 = devside.dev_imat2;
        double* d_prereduce = devside.dev_prereduce;

        //***** zero imat2
        size_t szb = roi_w * roi_h * sizeof(d_imat2[0]);
        CHECKERR(cudaMemset(d_imat2, 0, szb));

        //***** imat2 <-- ROI cloud 
        int nblo = whole_chunks2 (cloud_len, blockSize);
        kerImatFromShapeCloud << < nblo, blockSize >> > (d_imat2, d_cloud, cloud_len, roi_w, +1);
        CHECKERR(cudaDeviceSynchronize());
        CHECKERR(cudaGetLastError());

        int i;  // erosion iteration
        for (i = 0; i < max_n_erosions; i++)
        {
            //***** imat1 <-- imat2
            cudaMemcpy (d_imat1, d_imat2, szb, cudaMemcpyDeviceToDevice);

            //***** flag
            double pixelsRemainining = 0;
            CHECKERR(cudaMemcpy(&d_prereduce[0], &pixelsRemainining, sizeof(pixelsRemainining), cudaMemcpyHostToDevice));

            //***** erode once

            // v2
            int nblo = whole_chunks2(cloud_len, blockSize);
            kerErosion2 <<<nblo, blockSize>>> (d_imat1, d_imat2, roi_w, roi_h, d_prereduce, d_cloud, cloud_len);
            CHECKERR(cudaDeviceSynchronize());
            CHECKERR(cudaGetLastError());

            //***** flag (check if any pixel is NZ)
            CHECKERR(cudaMemcpy(&pixelsRemainining, &d_prereduce[0], sizeof(pixelsRemainining), cudaMemcpyDeviceToHost));
            if (pixelsRemainining == 0)
                break;
        }

        // Erosion i + 1 left no pixel, which is the count; a ROI still there after max_n_erosions
        // erosions reports max_n_erosions
        fval = i < max_n_erosions ? i + 1 : max_n_erosions;

        return true;
    }

}