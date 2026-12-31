.. _conventions:

Conventions
===========

A few conventions run through every feature family: which pixels make up a ROI, how intensities
become grey levels, which pixels count as background, which units a value is in, what a ROI of one
intensity returns, and how entropies take their logarithm. This page states each convention once
and summarises, in one table per topic, how each family applies it, in 2D and in 3D. The family
pages give the details, worked examples and measured values; each row links to its page.

.. tip::

   Three rules explain most surprises:

   - A pixel of intensity 0 inside the mask is a ROI pixel. The intensity and shape families use
     it; the 2D texture families treat it as background unless ``roi_zeros_as_data`` is on (see
     `Background`_).
   - The 2D texture families, and three of the 3D ones, bin intensities into 64 grey levels by
     default, counting from intensity 0, not from the ROI's minimum. IBSI mode turns the binning
     off (see `Grey levels`_ and `2D and 3D defaults`_).
   - Only the intensity families report values in the image's own units. Every other family that
     reads intensities works on the grey levels Nyxus stores (see `Intensity domain`_).


Example
-------

The script computes one intensity feature and two texture features of the 5 × 5 ROI of the texture
pages, of the same ROI with one pixel set to 0, and of a ROI of one intensity, with the default
settings and in IBSI mode:

.. literalinclude:: ../examples/conventions_example.py
   :language: python
   :start-after: # example-start
   :end-before: # example-end

Output:

.. code-block:: text

   ibsi=False  example         2.8000     0.3725  1654.7051
   ibsi=False  zero inside     2.7600     0.4282  1666.5031
   ibsi=False  constant        7.0000     0.0278  4096.0000
   ibsi=True   example         2.8000     0.3725     9.9006
   ibsi=True   zero inside     2.7600     0.4282     9.9709
   ibsi=True   constant        7.0000     0.0278    49.0000

- The pixel set to 0 is a ROI pixel for ``MEAN``, which drops from 2.8 to 69/25 = 2.76 in both
  modes.
- ``GLDM_SDE`` leaves that pixel out in both modes: the matrix counts 24 pixels and the value rises
  from 0.3725 to 0.4282. ``GLRLM_HGLRE_AVE`` leaves it out too, as every 2D texture family does.
- ``GLRLM_HGLRE_AVE`` weights runs by the square of their grey level. The default binning maps
  intensities 1 to 5 to levels 13, 26, 39, 52 and 64, so the value is 1654.7; IBSI mode keeps the
  intensities as grey levels and gives 9.90.
- The ROI of one intensity is a single grey level, 64 with the default binning and 7 in IBSI mode.
  Every pixel depends on all of its neighbours, so ``GLDM_SDE`` is small, 0.0278 in both modes, and
  ``GLRLM_HGLRE_AVE`` is the square of the level.


.. _conventions-roi:

The ROI
-------

A ROI is the set of pixels (voxels in 3D) of the label image that carry the ROI's label. Its
bounding box is the smallest rectangle (box) that holds them. The intensity of a pixel does not
decide whether it belongs to the ROI: a pixel of intensity 0 inside the mask is a ROI pixel, and a
pixel of the bounding box outside the mask is not.

Families that see only the ROI's pixels use every one of them, zeros included. Families that work
on the bounding box as an image fill the pixels outside the mask with 0, and then cannot tell them
apart from ROI pixels of intensity 0. The texture families are covered under `Background`_.

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * - Family
     - Pixels it reads
     - A ROI pixel of intensity 0
   * - :doc:`Intensity <Math/f_pixel_intensity>`, :doc:`3D intensity <Math/f_intensity_3d>`
     - The ROI's pixels
     - Counted; lowers ``MIN`` and ``MEAN``
   * - :doc:`Intensity histogram <Math/f_intensity_histogram>` (2D only)
     - The ROI's pixels
     - Counted; widens the bins when it is the ROI's minimum
   * - :doc:`Morphology <Math/f_morphology>`, :doc:`3D shape <Math/f_morphology_3d>`,
       :doc:`erosion <Math/f_erosion>`, :doc:`fractal dimension <Math/f_fractal_dimension>`
     - The ROI's mask; intensities are not used, except by the few intensity-weighted morphology
       features
     - Counted as part of the shape. The chords treat it as a gap
   * - :doc:`2D moments <Math/f_2dmoments>`
     - The ROI's pixels
     - Adds 1 to a shape moment and nothing to an intensity moment
   * - :doc:`Gabor <Math/f_gabor>`
     - The whole bounding box, with pixels outside the mask set to 0, and 0 beyond the box
     - The same as a pixel outside the mask
   * - :doc:`Zernike <Math/f_zernike>`
     - The bounding-box pixels inside the Zernike disk, weighted by intensity
     - Weight 0, like a pixel outside the mask, but it still extends the bounding box, which sets
       the radius, and a ROI whose other pixels share one intensity is then computed rather than
       given the ``--noval`` substitute
   * - :doc:`Image quality <Math/f_image_quality>`
     - The whole bounding box, with pixels outside the mask set to 0; ``POWER_SPECTRUM_SLOPE`` sets
       them to the mean of the ROI's pixels, and ``MAX_SATURATION`` and ``MIN_SATURATION`` count the
       ROI's pixels only
     - The same as a pixel outside the mask, except for ``POWER_SPECTRUM_SLOPE`` and the saturations,
       for which it is one of the ROI's pixels
   * - Texture families
     - The bounding box or the ROI's pixels, by family
     - See `Background`_

In whole-slide mode (whole-volume mode in 3D) the whole image, background included, is one ROI,
but without anisotropy its bounding box is one pixel or voxel larger than the image on every axis,
a known defect (`#493 <https://github.com/PolusAI/nyxus/issues/493>`__); see :ref:`large-images-whole`. In 3D, ``Nyxus3D.featurize_files(..., single_roi=True)`` is not
whole-volume mode: it merges every nonzero label of the mask into one ROI, leaves out voxels where
the mask is 0, and uses the box of the remaining voxels; passing the volumes as their own masks
gives the box of the nonzero voxels (see :doc:`Math/f_morphology_3d`). The 3D shape features then
describe that box rather than the mask, a known defect (`#494 <https://github.com/PolusAI/nyxus/issues/494>`__).


.. _conventions-grey-levels:

Grey levels
-----------

The texture families count grey levels, so they first turn intensities into a small set of integer
levels. Most of them share one rule, chosen by the sign of a grey-depth setting :math:`N`: the
global ``--coarseGrayDepth`` (Python ``coarse_gray_depth``, 64 by default), which every texture
family uses, or a family's own ``greydepth`` metaparameter, which overrides it for that family.
With :math:`x_{\max}` and :math:`x_{\min}` the ROI's largest and smallest intensity:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - :math:`N`
     - Grey level of intensity :math:`x`
     - Notes
   * - :math:`N > 0`, MATLAB-style (the default, 64)
     - :math:`\lfloor N x / x_{\max} \rfloor + 1`, capped at :math:`N`
     - The bins span 0 to :math:`x_{\max}`, not :math:`x_{\min}` to :math:`x_{\max}`, so a ROI
       whose intensities lie far from 0 uses only the top levels. An intensity on a level edge goes
       to the level above it: at 64 levels over a maximum of 196, intensity 147 is level 49. The
       formula puts intensity 0 at level 1; the 2D texture families keep it at level 0, the
       background level.
   * - :math:`N < 0`, PyRadiomics-style
     - :math:`\lfloor |N| (x - x_{\min}) / (x_{\max} - x_{\min}) \rfloor + 1`, capped at
       :math:`|N|`; a ROI of one intensity is one bin
     - :math:`|N|` equal-width bins over the ROI's own range, IBSI's fixed bin number. An
       intensity on a bin edge goes to the bin above it, as in PyRadiomics and MIRP (for a
       floating-point image, see :ref:`conventions-float-binning`). In 2D, intensity 0 stays
       level 0, the background level.
   * - :math:`N = 0`, or IBSI mode
     - :math:`x`
     - No binning: each integer intensity is a grey level. IBSI mode overrides every family's
       setting with 0, except the 2D GLCM constant-ROI test (see :ref:`glcm-possible-issues`).

``--coarseGrayDepth``, ``coarse_gray_depth`` and every ``greydepth`` metaparameter accept any
32-bit integer except :math:`-2^{31}`, and refuse a value that is not an integer. The magnitude
sizes per-ROI buffers and output columns, so a very large one exhausts memory. ``set_params``
accepts only the object's current ``coarse_gray_depth``; pass a different one to the constructor.
IBSI mode is described on its own page, :ref:`ibsi-mode`.

The 3D families read which voxels of the bounding box are the ROI's from the ROI's voxels, not
from a grey level. Under both binning schemes every ROI voxel gets level 1 or more, one at the
volume's lowest intensity included, and the rest of the box gets level 0, which the families skip.
With no binning a ROI voxel of intensity 0 has level 0 in GLCM, GLRLM, GLSZM and NGLDM. In a ROI
that holds such a voxel, GLDM, GLDZM and NGTDM add 1 to the level of every ROI voxel (see
`Background`_).

.. _conventions-float-binning:

Binning a floating-point image
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The intensity :math:`x` in the table above is the stored grey level, not the value in the file. A
floating-point image that is rescaled when it is loaded (see :ref:`intensity-units`) is therefore
discretized twice: its values are first rounded down to one of ``--fpimgdr`` (Python
``dynamic_range``) grey levels, 10000 by default, and those grey levels are then binned.
PyRadiomics bins the original values. A value close to a bin edge can fall in the neighbouring bin,
and the texture features then differ from those of PyRadiomics with the same number of bins.

The difference is largest for a ROI that covers a small part of the range the image is rescaled
from, because few grey levels are left for each of its bins. Unless ``--fpimgmin`` and
``--fpimgmax`` set it, that range runs from the lowest to the highest value among the pixels under
the mask, all ROIs together, or among all pixels when there is no mask. Pixels outside every ROI do
not widen it. A larger ``dynamic_range`` reduces the difference.

The table gives the largest difference from PyRadiomics (``binCount``) over 13 3D GLSZM and NGTDM
features of one ROI of 4139 voxels in a synthetic floating-point NIfTI volume, with
``coarse_gray_depth`` -32 and -64. Alone in the volume, the ROI spans the whole range. The narrow
ROI shares the volume with a second ROI of a much wider range, and spans 7% of the range:

.. list-table::
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - ROI
     - Bins
     - ``dynamic_range=10000``
     - ``dynamic_range=100000``
     - ``dynamic_range=1000000``
   * - Alone in the volume
     - 32
     - 0.39%
     - below 0.001%
     - below 0.001%
   * - Alone in the volume
     - 64
     - 0.13%
     - 0.008%
     - below 0.001%
   * - Narrow
     - 32
     - 4.1%
     - 0.30%
     - below 0.001%
   * - Narrow
     - 64
     - 5.7%
     - 0.21%
     - below 0.001%

To compare binned features of floating-point images with PyRadiomics, raise ``dynamic_range``, for
example to 1000000. That moves no voxel of the ROI above to a different bin, but no value
guarantees it: a ROI with more voxels, a smaller share of the range or more bins needs a larger
one. On the command line give ``--fpimgmin`` and ``--fpimgmax`` together with ``--fpimgdr``:
``--fpimgdr`` alone also switches the image to the fixed range 0 to 1.

- Do not raise it in IBSI mode or with a grey depth of 0. Every stored grey level is then a level
  of the texture matrix, and the matrix can become very large.
- It also changes the features computed on grey levels without binning, such as the intensity
  moments, Gabor and image quality. Compare features only between runs with the same setting.
- Integer images are not rescaled, so it does not affect them.

Families with their own binning rule
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two families do not use the shared rule:

- **NGLDM**, 2D and 3D, maps intensity :math:`x` to :math:`\lfloor N x / x_{\max} \rfloor` for a
  positive :math:`N`, the global ``--coarseGrayDepth``. Its levels run from 0 to :math:`N`, and
  every intensity below :math:`x_{\max}/N` gets level 0. A zero or negative :math:`N` follows the
  shared rule.
- The **intensity** and **intensity histogram** families bin only for their histograms, into
  :math:`|N|` equal-width bins from the ROI's minimum to its maximum, or 24 when :math:`N = 0`:
  ``ENTROPY``, ``UNIFORMITY``, ``HISTOGRAM`` (one column per bin) and ``IH_*``, which return the
  ``--noval`` substitute with a single bin. IBSI mode does not change these bins.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Family
     - 2D setting (default)
     - 3D setting (default)
   * - GLCM (:doc:`2D <Math/f_glcm>`, :doc:`3D <Math/f_glcm_3d>`)
     - ``--coarseGrayDepth`` or ``glcm/greydepth`` (64)
     - ``--coarseGrayDepth`` or ``3glcm/greydepth`` (64)
   * - GLRLM (:doc:`2D <Math/f_glrlm>`, :doc:`3D <Math/f_glrlm_3d>`)
     - ``--coarseGrayDepth`` (64)
     - ``--coarseGrayDepth`` or ``3glrlm/greydepth`` (64)
   * - GLSZM (:doc:`2D <Math/f_glszm>`, :doc:`3D <Math/f_glszm_3d>`)
     - ``--coarseGrayDepth`` (64)
     - ``--coarseGrayDepth`` or ``3glszm/greydepth`` (64)
   * - GLDM (:doc:`2D <Math/f_gldm>`, :doc:`3D <Math/f_gldm_3d>`)
     - ``--coarseGrayDepth`` (64)
     - ``--coarseGrayDepth`` or ``3gldm/greydepth`` (64)
   * - GLDZM (:doc:`2D <Math/f_gldzm>`, :doc:`3D <Math/f_gldzm_3d>`)
     - ``--coarseGrayDepth`` (64)
     - ``--coarseGrayDepth`` (64); 0 turns binning off. No metaparameter.
   * - NGLDM (:doc:`2D <Math/f_ngldm>`, :doc:`3D <Math/f_ngldm_3d>`)
     - ``--coarseGrayDepth`` (64), NGLDM's own rule
     - ``--coarseGrayDepth`` (64), NGLDM's own rule. No metaparameter.
   * - NGTDM (:doc:`2D <Math/f_ngtdm>`, :doc:`3D <Math/f_ngtdm_3d>`)
     - ``--coarseGrayDepth`` (64)
     - ``--coarseGrayDepth`` or ``3ngtdm/greydepth`` (64)
   * - ``ENTROPY``, ``UNIFORMITY``, ``HISTOGRAM`` (:doc:`2D <Math/f_pixel_intensity>`),
       ``3ENTROPY``, ``3UNIFORMITY`` (:doc:`3D <Math/f_intensity_3d>`)
     - ``--coarseGrayDepth`` (64) histogram bins; the sign is ignored
     - ``--coarseGrayDepth`` (64) histogram bins; the sign is ignored
   * - :doc:`Intensity histogram <Math/f_intensity_histogram>`
     - ``--coarseGrayDepth`` (64) bins, the sign ignored; computed only in IBSI mode
     - No 3D family

The other families, morphology, moments, Gabor, Zernike, erosion, fractal dimension and image
quality, do not bin. ``--coarseGrayDepth`` and IBSI mode do not change them.

Grey-level-weighted texture features, such as grey level variance or the high and low grey level
emphases, use the level's value, so they change with the grey-depth setting and with the
intensity scale. Compare them only between runs with the same setting; each texture page shows the
size of the effect under *Possible issues*.


.. _conventions-2d-3d:

2D and 3D defaults
------------------

The 3D texture families are not the 2D families with one more axis. With the default settings
they differ in these ways:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Topic
     - 2D
     - 3D
   * - Default binning
     - Every texture family bins into 64 levels.
     - Every texture family bins into 64 levels. ``--coarseGrayDepth=0`` turns binning off; for
       GLRLM, GLSZM and GLDM that gives the IBSI-mode values.
   * - Directions
     - GLCM uses 0°, 45°, 90° and 135° (``--glcmAngles``); GLRLM always uses all four.
     - GLCM and GLRLM use the 13 directions of the 26-voxel neighbourhood; no setting selects
       them.
   * - What a plain code reports
     - ``GLCM_*`` and ``GLRLM_*`` have one column per angle, ``_0`` to ``_135``, plus ``_AVE``.
     - ``3GLCM_*`` and ``3GLRLM_*`` have one column per direction, ``_0`` to ``_12``, plus
       ``_AVE``. ``3GLRLM_*_AVE`` averages the 13 directions; ``3GLCM_*_AVE`` averages the
       directions that have voxel pairs, all 13 unless the ROI is no longer than the GLCM offset
       along some of them.
   * - Zones
     - GLSZM and GLDZM zones are 8-connected.
     - GLSZM and GLDZM zones are 26-connected.
   * - GLDZM distance
     - The city-block distance to the nearest pixel outside the ROI, as IBSI defines it. A pixel of
       intensity 0 counts as outside unless ``roi_zeros_as_data`` is on.
     - The city-block distance to the nearest voxel outside the ROI, as IBSI defines it.
   * - Background
     - Every family leaves pixels of intensity 0 out, outside the mask and inside it, in every mode,
       unless ``roi_zeros_as_data`` is on.
     - Every family takes the mask from the ROI's voxels and leaves the voxels outside it out, in
       every mode. See `Background`_.
   * - Constant ROI
     - Every GLCM feature returns the substitute.
     - Most 3D GLCM features return their limiting values. See
       `Constant ROIs and missing values`_.
   * - Neighbourhood size
     - Fixed at distance 1, except the GLCM offset, ``--glcmOff`` or ``glcm/offset`` from Python.
     - Fixed at distance 1, except the GLCM offset, ``--glcmOff`` or ``3glcm/offset`` from Python,
       and the NGTDM radius, ``3ngtdm/radius``.
   * - Voxel count
     - GLSZM's :math:`N_p` counts the ROI pixels of nonzero intensity.
     - GLSZM's :math:`N_v` counts the voxels of the mask.

The 3D family pages state these differences in their own *Settings* and *Possible issues*
sections, for example :ref:`glcm-3d-possible-issues` and :ref:`ngtdm-3d-possible-issues`.


.. _conventions-background:

Background
----------

The texture families build their matrices on the ROI's bounding box. By default the 2D families
decide what is background by intensity, as CellProfiler does: a pixel of intensity 0 is left out,
whether it lies outside the mask or inside it, in every mode. The MATLAB-style binning formula
would put intensity 0 at level 1; the 2D families keep it at level 0, the background level, under
every binning. 2D NGLDM reads the mask and also leaves out ROI pixels of intensity 0. Every 3D
family uses the mask and leaves the voxels outside it out in every mode; under either binning
scheme a 3D ROI voxel gets level 1 or more, whatever its intensity. ROIs that fill their bounding
box with non-zero intensities are not affected by the 2D rule. A ROI pixel of intensity 0 still
sets the bottom of the ROI's range, so PyRadiomics-style binning spreads the other pixels over the
range from 0 rather than from their own minimum; MATLAB-style binning counts from 0 in any case, and
raw levels are not binned. Intensity 0 is the stored grey
level: an image with negative values is shifted up by its minimum, so its lowest value is at 0 and
its ROI pixels of that value are background too (see `Intensity domain`_);
``roi_zeros_as_data=True`` keeps them.

.. list-table::
   :header-rows: 1
   :widths: 18 30 26 26

   * - Family
     - Pixels outside the mask, default settings
     - Pixels outside the mask, IBSI mode
     - ROI pixels of intensity 0
   * - :doc:`GLCM <Math/f_glcm>`
     - Pairs with them are not counted
     - Not counted
     - Not counted, in every mode
   * - :doc:`GLRLM <Math/f_glrlm>`
     - Excluded
     - Excluded
     - Excluded, in every mode
   * - :doc:`GLSZM <Math/f_glszm>`
     - In no zone, and not counted in :math:`N_p`
     - The same
     - As pixels outside the mask, in every mode
   * - :doc:`GLDM <Math/f_gldm>`
     - Excluded
     - Excluded
     - Excluded, in every mode
   * - :doc:`GLDZM <Math/f_gldzm>`
     - In no zone, not counted in :math:`N_v`; a pixel that shares an edge with one is at
       distance 1
     - The same
     - As pixels outside the mask, in every mode
   * - :doc:`NGLDM <Math/f_ngldm>`
     - Excluded, as centres and as neighbours
     - Excluded
     - Excluded, as centres and as neighbours, in every mode
   * - :doc:`NGTDM <Math/f_ngtdm>`
     - Excluded, as pixels and as neighbours
     - Excluded, as pixels and as neighbours
     - As pixels outside the mask, in every mode
   * - :doc:`3D GLCM <Math/f_glcm_3d>`
     - Not counted
     - Not counted
     - Binned: level 1 or more, counted. No binning: pairs with them are not counted.
   * - :doc:`3D GLRLM <Math/f_glrlm_3d>`
     - Excluded
     - Excluded
     - Binned: level 1 or more, counted. No binning: as voxels outside the mask.
   * - :doc:`3D GLSZM <Math/f_glszm_3d>`
     - In no zone, and not counted in :math:`N_v`
     - The same
     - Binned: level 1 or more, counted. No binning: in no zone, but counted in :math:`N_v`.
   * - :doc:`3D GLDM <Math/f_gldm_3d>`
     - Excluded
     - Excluded
     - Binned: level 1 or more, counted. No binning: every level of the ROI is raised by one, so
       the voxel is counted at level 1.
   * - :doc:`3D GLDZM <Math/f_gldzm_3d>`
     - In no zone; outside the ROI for the distances
     - The same
     - Binned: level 1 or more, counted. No binning: every level of the ROI is raised by one, so
       the voxel keeps its zone.
   * - :doc:`3D NGLDM <Math/f_ngldm_3d>`
     - Excluded, as centres and as neighbours
     - Excluded
     - Centres at grey level 0, except under PyRadiomics-style binning, which gives them level 1
   * - :doc:`3D NGTDM <Math/f_ngtdm_3d>`
     - Excluded, as centres and as neighbours
     - Excluded
     - Counted as ROI voxels, in every mode

"Excluded" means that a pixel is neither counted nor used as a neighbour. Each family page shows
the effect on a mask that leaves pixels of the bounding box out, under *Possible issues*: for
example :ref:`glrlm-possible-issues` and :ref:`gldzm-possible-issues`.

The 2D rows of the table describe the default. With ``roi_zeros_as_data=True`` in the Python API, or
``--roiZerosAsData=true`` on the command line, the 2D families read ROI membership from the mask, as
PyRadiomics and MIRP do: every pixel of the mask, intensity 0 included, is binned into a grey level of
1 or more, and only the pixels of the bounding box outside the mask are excluded, under
PyRadiomics-style and MATLAB-style binning alike. Counts of ROI pixels, such as :math:`N_p` in GLRLM
and GLSZM and :math:`N_v` in GLDZM, then count the pixels of the mask. 2D NGLDM then keeps its
pixels of intensity 0 as centres and neighbours, at level 1 under PyRadiomics-style binning and at
level 0 under its own positive scheme. The setting is the switch between the two conventions: off,
the CellProfiler one; on, the PyRadiomics and MIRP one. Under PyRadiomics-style
binning the 2D families then match their reference on ROIs with pixels of intensity 0, which an
oracle test asserts for each family: GLCM, GLRLM, GLSZM, GLDM and NGTDM match PyRadiomics, NGLDM and
GLDZM match MIRP.

The setting needs a binning whose ROI levels start at 1, so it is refused with raw levels: with
``coarse_gray_depth=0`` (``--coarseGrayDepth=0``), with a ``glcm/greydepth`` of 0, and in IBSI mode,
where a pixel of intensity 0 keeps level 0, the level of the background; while it is on,
``set_params(ibsi=True)`` is refused too. It is off by default, takes a ``bool``, is fixed when a
``Nyxus`` object is constructed, and does not change the 3D families, which read the mask already: a
3D command line ignores ``--roiZerosAsData``.


.. _conventions-intensity-domain:

Intensity domain
----------------

Nyxus stores pixels as unsigned integer grey levels. When it reads an image from a file it maps the
stored values to grey levels and records the map: an integer image without negative values is used
as it is, an image with negative values is shifted up by its minimum, and a floating-point image is
rescaled to ``0 .. --fpimgdr`` grey levels. :ref:`intensity-units` gives the full rules. Arrays
passed to ``Nyxus.featurize`` or ``ImageQuality.featurize`` are converted to unsigned integers,
each image shifted up by its own minimum when it holds negative values, and truncated; no map is
recorded for them.

Integer storage has a cost for floating-point images, described below, and these benefits:

- The texture matrices count how often levels occur or meet, so they need a limited set of discrete
  levels. In raw floating-point data almost every pixel would be a level of its own.
- Whether two pixels have the same level is an exact comparison, without a tolerance.
- Images of every pixel type go through the same feature code.
- The integers of an integer image are kept, at most shifted, so nothing is lost.

Only the intensity families convert their values back through the map:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Family
     - Values are reported in
   * - :doc:`Intensity <Math/f_pixel_intensity>`, :doc:`3D intensity <Math/f_intensity_3d>`
     - The image's own units, for an image read from a file. Location features go through the
       whole map, spreads through its slope, variances through its square. In-memory arrays are
       reported in the stored grey levels.
   * - :doc:`Intensity histogram <Math/f_intensity_histogram>`
     - ``_VAL`` features: the image's own units, for an image read from a file. ``_IDX``
       features: bin numbers.
   * - Texture families
     - Grey levels after binning, or the stored grey levels in IBSI mode
   * - :doc:`2D moments <Math/f_2dmoments>` (intensity moments), the intensity-weighted
       :doc:`morphology <Math/f_morphology>` features, :doc:`Gabor <Math/f_gabor>`,
       :doc:`Zernike <Math/f_zernike>`, :doc:`image quality <Math/f_image_quality>`
     - The stored grey levels, without binning
   * - :doc:`Radial distribution <Math/f_radial_distribution>`
     - Ratios of the stored grey levels, without a unit: a map that only scales the intensities does
       not change them
   * - :doc:`Morphology <Math/f_morphology>`, :doc:`3D shape <Math/f_morphology_3d>`,
       :doc:`erosion <Math/f_erosion>`, :doc:`fractal dimension <Math/f_fractal_dimension>`
     - Do not depend on intensities

A map that shifts the intensities, such as the offset applied to a CT image, therefore changes
features that depend on the grey levels' distance from 0: the default texture binning, the Zernike
weights, the Gabor scores, the intensity moments and the radial distribution. It also puts the
image's lowest value at grey level 0, which the 2D texture families treat as background by default
(see `Background`_): to keep the ROI pixels of that value in their matrices, use ``roi_zeros_as_data=True``
(``--roiZerosAsData=true``).

On a floating-point image every feature computed on grey levels depends on ``--fpimgdr``,
``--fpimgmin`` and ``--fpimgmax``. That includes the binned texture features: see
:ref:`conventions-float-binning`.


.. _conventions-units:

Units, pixel size and anisotropy
--------------------------------

Nyxus measures in pixels and voxels. It applies a physical pixel size to one feature only,
``AREA_UM2``.

- **Lengths** are in pixels (2D) or voxels (3D), **areas** in pixels, and **volumes** in cubic
  voxels. ``3AREA`` is a mesh area in squared voxels. Angles are in degrees, except the chord
  angles, which are in radians. Run lengths, zone sizes and zone distances count pixels or voxels,
  whatever the spacing.
- **Pixel size.** ``--pixelsPerCentimeter=p`` gives a pixel size of :math:`10^4 / p` micrometres
  and the Python ``pixels_per_micron=p`` one of :math:`1 / p`. ``AREA_UM2`` is the pixel count
  times the squared pixel size. When neither is given it cannot be computed and is the
  ``--noval`` substitute (see :ref:`conventions-missing`). No other feature uses the pixel size.
  With anisotropy factors on an image read from a file, the pixel count is of the resampled ROI,
  so give the size of a resampled pixel: the acquired size along an axis divided by its factor.
  The ``phys_x``, ``phys_y`` and ``phys_z`` output columns report the file's own pixel size (see
  :ref:`output`).
- **Anisotropy.** A scale factor per axis gives the size of a pixel or voxel along that axis,
  relative to the other axes. Geometric features use it: intensity and texture features are
  computed on the pixels or voxels as acquired and report the same values with or without it. A
  factor of 1 counts as unset.

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Dimension
     - Settings
     - Effect
   * - 2D
     - ``--anisox``, ``--anisoy``; Python ``anisotropy_x``, ``anisotropy_y``
     - Files only: arrays passed to ``Nyxus.featurize`` are featurized without anisotropy. The
       geometric features are computed on the ROI resampled by nearest-neighbour sampling, in
       pixels of the resampled grid: with ``anisotropy_x=2``, ``AREA_PIXELS_COUNT``,
       ``BBOX_WIDTH`` and ``CENTROID_X`` are those of a ROI twice as wide. The intensity-weighted
       geometric features (``EDGE_*``, ``WEIGHTED_CENTROID_X`` and ``_Y``, ``MASS_DISPLACEMENT``,
       ``IMOM_*``, the radial distribution and ``ZERNIKE2D``) are computed on the pixels as
       acquired, each at its position scaled by the factors. The intensity, texture, Gabor and
       image quality features do not change.
   * - 3D
     - ``--anisox``, ``--anisoy``, ``--anisoz``; Python ``anisotropy_x``, ``anisotropy_y``,
       ``anisotropy_z``; or ``--use-physical-spacing=true`` (Python ``use_physical_spacing``)
     - The volume (3D or 2.5D) is featurized on its voxels as acquired, and the 3D
       shape features scale their coordinates by the factors: the volumes scale by the factors'
       product, ``3AREA`` is the area of the mesh on the scaled grid, which no single factor
       relates to the unscaled area, and the axis lengths are those of the scaled coordinates. The
       3D intensity and
       texture features do not change. ``use_physical_spacing`` takes the factors from the OME
       ``PhysicalSize`` values, scaled so that the smallest is 1. A factor other than 1 in any
       ``anisotropy_*`` / ``--aniso*`` replaces the physical spacing on all three axes; the axes
       not given then use 1.

:ref:`volumetric` describes the 3D spacing options with an example.


.. _conventions-missing:

Constant ROIs and missing values
--------------------------------

A feature that cannot be computed, such as a division by zero or a texture matrix with no grey
level, is reported as the ``--noval`` substitute, 0 by default. The Python classes have no
``noval`` option and always use 0. Values that are still NaN or infinite when the results are
written become ``--noval`` in CSV files and in pandas, and ``-0.0`` in Arrow and Parquet files, so
the tables hold no NaN (see :ref:`output`). On the command line, a ``--noval`` that no real value
can take, such as ``--noval=-999``, tells these cells apart from real zeros in CSV output. A GLCM
``_AVE`` column can average the substitute of a direction that leaves a feature undefined
(:doc:`Math/f_glcm`), so it can hold a value that is neither. In Arrow and Parquet files the values
that are still NaN or infinite at output time are ``-0.0`` whatever ``--noval`` is, and some real
values are also ``-0.0``, so these cells cannot be told apart from zeros there.

A ROI whose pixels all have one intensity is the case the families treat most differently.
Without ``roi_zeros_as_data`` the 2D texture families treat a ROI pixel of intensity 0 as
background (see `Background`_), so for them a ROI is also constant when its pixels of nonzero
intensity all have one, and a ROI whose pixels all have intensity 0 has no grey level: every
texture feature is then the substitute. The table gives what each family reports for a constant
ROI of nonzero intensity:

.. list-table::
   :header-rows: 1
   :widths: 22 42 36

   * - Family
     - 2D
     - 3D
   * - Intensity (:doc:`2D <Math/f_pixel_intensity>`, :doc:`3D <Math/f_intensity_3d>`)
     - Defined: the location features return the intensity, the dispersions 0 (``ENTROPY`` about
       :math:`-3 \times 10^{-16}`), ``UNIFORMITY`` 1; ``COVERED_IMAGE_INTENSITY_RANGE`` is 0, or 1
       when the whole image holds that one intensity
     - The same, with ``3ENTROPY`` and ``3COVERED_IMAGE_INTENSITY_RANGE``
   * - :doc:`Intensity histogram <Math/f_intensity_histogram>`
     - Every ``IH_*`` feature returns the substitute
     - No 3D family
   * - GLCM (:doc:`2D <Math/f_glcm>`, :doc:`3D <Math/f_glcm_3d>`)
     - Every feature returns the substitute, the ``_AVE`` columns included
     - Limiting values (``3GLCM_ASM`` 1, ``3GLCM_CONTRAST`` 0); ``3GLCM_CORRELATION`` and
       ``3GLCM_INFOMEAS1`` return the substitute
   * - GLRLM, GLSZM, GLDM, GLDZM, NGLDM
     - Computed from a matrix of one grey level, as in IBSI, PyRadiomics and MIRP
     - The same
   * - NGTDM (:doc:`2D <Math/f_ngtdm>`, :doc:`3D <Math/f_ngtdm_3d>`)
     - IBSI's values in every binning mode: coarseness :math:`10^6`, the other four 0
     - The same
   * - :doc:`Gabor <Math/f_gabor>`
     - Every column is 0, whatever ``--noval`` is
     - No 3D family
   * - :doc:`Zernike <Math/f_zernike>`
     - All 30 columns return the substitute
     - No 3D family
   * - :doc:`Erosion <Math/f_erosion>`
     - The counts of the ROI's shape, as for any other ROI; intensities are not used
     - No 3D family
   * - :doc:`Image quality <Math/f_image_quality>`
     - ``MAX_SATURATION`` and ``MIN_SATURATION`` 1, ``POWER_SPECTRUM_SLOPE`` and ``SHARPNESS`` 0;
       the focus scores are not 0
     - No 3D family

The table is for a ROI that fills its bounding box. A constant ROI that does not fill it can gain
the pixels outside the mask as a second grey level, and its features are then computed from both:
3D GLCM with the default binning (see `Background`_).
The focus scores and ``SHARPNESS`` also read the zeros outside the mask, so their values differ too.
The saturations count the ROI's pixels only, and ``POWER_SPECTRUM_SLOPE`` fills the rest with the ROI's
mean and scores the constant ROI as 0.
Morphology, 3D shape, fractal dimension and the shape moments do not depend on intensity, and a
constant ROI changes nothing for them.


.. _conventions-entropy:

Entropy logarithm
-----------------

Every entropy is in bits, a base-2 logarithm. Two kinds of logarithm are in use:

- **A fast approximation** in the GLCM, GLRLM, GLSZM and GLDM families, 2D and 3D. It works in
  single precision and replaces :math:`\log_2` of the significand by a quadratic fit. It is a
  deliberate fast path, kept for speed. A single :math:`\log_2 p` is off by up to 0.009, mostly
  upward. An entropy is a probability-weighted sum, so its error is a probability-weighted average
  of the per-term errors: at most 0.009 bits, and it usually reads slightly low. On the worked
  examples the families' entropies differ from an exact logarithm by a relative
  :math:`3.1 \times 10^{-3}` at most (0 where every probability is a power of 2). On random
  distributions the relative error reaches about :math:`8 \times 10^{-3}`, and it grows without
  bound as the entropy goes to 0. Measures derived from entropies can differ more:
  ``GLCM_INFOMEAS1``, a difference of two entropies divided by a third, by up to
  :math:`7 \times 10^{-3}` on the worked example. Reference tools are therefore compared with
  these features at a looser tolerance.
- **The exact logarithm**, in double precision, everywhere else that an entropy appears.

.. list-table::
   :header-rows: 1
   :widths: 24 34 14 28

   * - Family
     - Features
     - Logarithm
     - Relative difference from exact, worked example
   * - :doc:`GLCM <Math/f_glcm>`
     - ``ENTROPY``, ``JE``, ``DIFENTRO``, ``SUMENTROPY``, ``INFOMEAS1``, ``INFOMEAS2``
     - Fast
     - IBSI mode, over the four angles: entropies up to :math:`3.1 \times 10^{-3}`
       (``DIFENTRO``), exact where every probability is a power of 2 (``SUMENTROPY_45``);
       ``INFOMEAS2`` up to :math:`3.0 \times 10^{-3}`, ``INFOMEAS1`` up to
       :math:`5.6 \times 10^{-3}`. Default settings: ``INFOMEAS1`` up to
       :math:`7.0 \times 10^{-3}`
   * - :doc:`3D GLCM <Math/f_glcm_3d>`
     - The same, as ``3GLCM_*``
     - Fast
     - :math:`2 \times 10^{-4}` (``JE``) to :math:`2 \times 10^{-3}` (``INFOMEAS1``)
   * - :doc:`GLRLM <Math/f_glrlm>`, :doc:`3D GLRLM <Math/f_glrlm_3d>`
     - ``RE``
     - Fast
     - :math:`2 \times 10^{-4}` to :math:`1.2 \times 10^{-3}` (``GLRLM_RE`` over the four
       angles), :math:`1.6 \times 10^{-3}` (``3GLRLM_RE``)
   * - :doc:`GLSZM <Math/f_glszm>`, :doc:`3D GLSZM <Math/f_glszm_3d>`
     - ``ZE``
     - Fast
     - :math:`7.1 \times 10^{-4}`, :math:`2.9 \times 10^{-4}`
   * - :doc:`GLDM <Math/f_gldm>`, :doc:`3D GLDM <Math/f_gldm_3d>`
     - ``DE``
     - Fast
     - :math:`1.1 \times 10^{-3}`, :math:`5.7 \times 10^{-4}`
   * - :doc:`GLDZM <Math/f_gldzm>`, :doc:`3D GLDZM <Math/f_gldzm_3d>`
     - ``ZDE``
     - Exact
     - :math:`10^{-15}` or less
   * - :doc:`NGLDM <Math/f_ngldm>`, :doc:`3D NGLDM <Math/f_ngldm_3d>`
     - ``DCENT``
     - Exact
     - :math:`10^{-15}` or less
   * - :doc:`Intensity <Math/f_pixel_intensity>`, :doc:`3D intensity <Math/f_intensity_3d>`,
       :doc:`intensity histogram <Math/f_intensity_histogram>`
     - ``ENTROPY``, ``3ENTROPY``, ``IH_ENTROPY_VAL``, ``IH_ENTROPY_IDX``
     - Exact
     - —

NGTDM has no entropy feature. In GPU builds run with ``--useGpu=true`` on the command line, 2D
GLSZM zone entropy is summed on the GPU with the exact logarithm in single precision.
