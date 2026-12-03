#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>
#include "../src/nyx/features/3d_surface.h"   // D3_SurfaceFeature
#include "../src/nyx/features/pixel.h"        // Pixel3
#include "../src/nyx/roi_cache.h"             // LR
#include "test_3d_morphology_common.h"        // gtest, <string>, agrees_gt

// ---------------------------------------------------------------------------------------------------
// Analytic oracle for 3MESH_VOLUME, 3VOLUME_CONVEXHULL, 3AREA and the five ratios built on 3AREA,
// 3VOXEL_VOLUME, and the principal-axis features of a box in whole-volume mode. The goldens are
// closed-form geometry rather than another tool's output, so they hold at every precision and on every
// platform, and they establish the features independently of the MIRP rows next door.
//
// Provenance (SPEC 6.4):
//   tool      = analytic (SPEC 4 token); no external reference is involved
//   quantity  = IBSI section 3.1 volume (mesh) and area (mesh) -- the volume enclosed by the
//               marching-cubes surface of the mask at the 0.5 isolevel, which for a binary field puts
//               every vertex on the midpoint between an in-ROI and an out-of-ROI voxel, and that
//               surface's area; the volume of the convex hull of the surface's vertices; IBSI's
//               volume-area ratios over the two mesh measures; IBSI volume (voxel counting), the voxel
//               count times a voxel's volume; and the axis lengths, elongation and flatness from the
//               sample covariance of a box's voxel centres
//   recipe   = morphology3d.analytic_lattice_solids
//   fixture   = voxel clouds built in this file; nothing is read from disk
//
// Every golden here is exact and pinned at rel=1e-12, and 3VOXEL_VOLUME, an integer count times the
// spacing, at exact equality. The shapes are chosen so the convention is the
// whole difference between passing and failing: counting voxels returns 1 for the single voxel where
// the octahedron encloses 1/6, counting exposed faces returns 6 where its area is sqrt 3, and the hull
// of the voxel centres falls short of the hull of the mesh by half a lattice step on every face.
// ---------------------------------------------------------------------------------------------------

// Runs D3_SurfaceFeature over a synthetic voxel cloud of sx x sy x sz voxels -- the features
// themselves, not the mesh helpers, so these assertions cover the same code path the phantom fixtures
// do. single_roi selects the whole-volume branch, which takes the ROI to be its bounding box and
// evaluates the bevelled-box closed form instead of meshing the cloud. fvals receives every feature.
static void calculate_3d_morphology_fvals_on_cloud (const std::vector<Pixel3>& cloud,
                                                    bool single_roi,
                                                    double sx, double sy, double sz,
                                                    std::vector<std::vector<double>>& fvals)
{
    ASSERT_FALSE (cloud.empty());

    LR r;
    r.set_spacing (sx, sy, sz);
    r.raw_pixels_3D = cloud;
    r.aabb.init_x (cloud[0].x);
    r.aabb.init_y (cloud[0].y);
    r.aabb.init_z (cloud[0].z);
    for (size_t i = 0; i < cloud.size(); i++)
    {
        r.aabb.update_x (cloud[i].x);
        r.aabb.update_y (cloud[i].y);
        r.aabb.update_z (cloud[i].z);
        r.zplanes[(int)cloud[i].z].push_back (i);
    }

    Fsettings s;
    s.resize ((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SINGLEROI].bval = single_roi;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;

    ASSERT_NO_THROW (r.initialize_fvals());
    D3_SurfaceFeature f;
    ASSERT_NO_THROW (f.calculate (r, s));
    f.save_value (r.fvals);
    fvals = r.fvals;
}

// calculate_3d_morphology_fvals_on_cloud() on unit voxels, for the two volumes. hull_volume, when
// given, receives 3VOLUME_CONVEXHULL.
static void calculate_3d_morphology_on_cloud (const std::vector<Pixel3>& cloud,
                                              double& mesh_volume,
                                              bool single_roi = false,
                                              double* hull_volume = nullptr)
{
    std::vector<std::vector<double>> fvals;
    calculate_3d_morphology_fvals_on_cloud (cloud, single_roi, 1., 1., 1., fvals);
    if (::testing::Test::HasFatalFailure())
        return;

    mesh_volume = fvals[(int)Nyxus::Feature3D::MESH_VOLUME][0];
    if (hull_volume)
        *hull_volume = fvals[(int)Nyxus::Feature3D::VOLUME_CONVEXHULL][0];
}

// A solid w x h x d box comes out bevelled: each of the 4*(w+h+d-3) cells along an interior edge run,
// and each of the 8 corner cells, cuts a fixed amount off the staircase. The enclosed volume is
// therefore an exact function of w, h and d, and since the bevelled box is convex it is also the
// volume of the hull of its vertices.
static double morphology_3d_bevelled_box_volume (int w, int h, int d)
{
    const double edgecells = double(w) + double(h) + double(d) - 3.;
    return double(w) * h * d - edgecells / 2. - 5. / 6.;
}

static std::vector<Pixel3> morphology_3d_box_cloud (int w, int h, int d, int x0, int y0, int z0)
{
    std::vector<Pixel3> cloud;
    for (int x = 0; x < w; x++)
        for (int y = 0; y < h; y++)
            for (int z = 0; z < d; z++)
                cloud.push_back (Pixel3(x + x0, y + y0, z + z0, 1000));
    return cloud;
}

// The area of a solid w x h x d box's bevelled surface on a grid of sx x sy x sz voxels. The surface
// is 26 planar pieces whose area no triangulation changes, one facing each direction n in
// {-1,0,1}^3 other than 0: 6 faces, 12 edge strips and 8 corners. Each piece is a product of two
// parts. Along every axis where n is 0, the piece spans the box less one voxel, (L-1)*s. Along the
// axes where n is not 0, it is the simplex spanned by the half-voxel steps out along them, s/2 each:
// a point for a face, the segment between two steps for an edge, the triangle on three for a corner.
// The pieces are summed one by one here; D3_SurfaceFeature::set_whole_box takes the same surface
// grouped by kind. A one-voxel box is the octahedron, all corners. On a cubic grid the sum is
// 2(wh+hd+wd) - 2(w+h+d-3)(2-sqrt 2) - (6-sqrt 3), which the test below checks as well.
static double morphology_3d_bevelled_box_area (int w, int h, int d, double sx, double sy, double sz)
{
    const double L[3] = { double(w), double(h), double(d) }, s[3] = { sx, sy, sz };
    double area = 0.;
    for (int nx = -1; nx <= 1; nx++)
        for (int ny = -1; ny <= 1; ny++)
            for (int nz = -1; nz <= 1; nz++)
            {
                const int n[3] = { nx, ny, nz };
                double flat = 1., half[3];
                int k = 0;
                for (int i = 0; i < 3; i++)
                    if (n[i] == 0)
                        flat *= (L[i] - 1.) * s[i];
                    else
                        half[k++] = s[i] / 2.;

                if (k == 1)
                    area += flat;
                else if (k == 2)
                    area += flat * std::sqrt (half[0] * half[0] + half[1] * half[1]);
                else if (k == 3)
                    area += 0.5 * std::sqrt (half[0] * half[0] * half[1] * half[1] + half[1] * half[1] * half[2] * half[2]
                        + half[0] * half[0] * half[2] * half[2]);
            }
    return area;
}

// 3AREA and the five ratios on boxes of non-cubic voxels: the area against the closed form above, and
// each ratio against IBSI's definition over that area and the bevelled box's mesh volume. The grids are
// unequal on every axis, so a spacing applied to the wrong axis misses the area, and a voxel-counting
// volume in a ratio misses that ratio. The cubic grid checks the closed form against the isotropic one.
// Each test names the features it holds, and only those are checked, so the call reads as the list of
// what that test asserts; a feature the helper has no closed form for fails rather than passing unread.
static void assert_3d_morphology_box_areas_match_closed_form (bool single_roi, std::initializer_list<Nyxus::Feature3D> features)
{
    ASSERT_GT (features.size(), 0u);
    const int boxes[][3] = { {1,1,1}, {1,4,9}, {2,2,2}, {3,5,2}, {4,5,6}, {5,7,11}, {8,8,8} };
    const double grids[][3] = { {1., 1., 1.}, {1.3, 0.8, 2.5}, {0.5, 2., 1.} };

    for (const auto& b : boxes)
        for (const auto& g : grids)
        {
            const int w = b[0], h = b[1], d = b[2];
            const double sx = g[0], sy = g[1], sz = g[2];

            const auto cloud = morphology_3d_box_cloud (w, h, d, 3, 3, 3);
            std::vector<std::vector<double>> fvals, general;
            calculate_3d_morphology_fvals_on_cloud (cloud, single_roi, sx, sy, sz, fvals);
            if (::testing::Test::HasFatalFailure())
                return;
            // the whole-volume branch is also held to the general path's own value for the same box,
            // so it cannot pass on an error it shares with the closed form here
            if (single_roi)
            {
                calculate_3d_morphology_fvals_on_cloud (cloud, false, sx, sy, sz, general);
                if (::testing::Test::HasFatalFailure())
                    return;
            }

            const double A = morphology_3d_bevelled_box_area (w, h, d, sx, sy, sz),
                V = morphology_3d_bevelled_box_volume (w, h, d) * sx * sy * sz;
            if (sx == 1. && sy == 1. && sz == 1.)
                ASSERT_TRUE (agrees_gt (A, 2. * (double(w) * h + double(h) * d + double(w) * d) - 2. * (w + h + d - 3.) * (2. - std::sqrt(2.)) - (6. - std::sqrt(3.)), 1e12))
                    << w << "x" << h << "x" << d << " closed form on the cubic grid";

            const struct { Nyxus::Feature3D f; const char* name; double want; } expect[] = {
                { Nyxus::Feature3D::AREA, "3AREA", A },
                { Nyxus::Feature3D::AREA_2_VOLUME, "3AREA_2_VOLUME", A / V },
                { Nyxus::Feature3D::COMPACTNESS1, "3COMPACTNESS1", V / std::sqrt(M_PI * A * A * A) },
                { Nyxus::Feature3D::COMPACTNESS2, "3COMPACTNESS2", 36. * M_PI * V * V / (A * A * A) },
                { Nyxus::Feature3D::SPHERICAL_DISPROPORTION, "3SPHERICAL_DISPROPORTION", A / std::cbrt(36. * M_PI * V * V) },
                { Nyxus::Feature3D::SPHERICITY, "3SPHERICITY", std::cbrt(36. * M_PI * V * V) / A }
            };
            for (const auto f : features)
            {
                const auto e = std::find_if (std::begin(expect), std::end(expect), [f](const auto& x) { return x.f == f; });
                ASSERT_NE (e, std::end(expect)) << "no closed form for feature " << (int)f;
                const double got = fvals[(int)e->f][0];
                ASSERT_TRUE (agrees_gt (got, e->want, 1e12)) << w << "x" << h << "x" << d << " at (" << sx << ", " << sy << ", " << sz
                    << ") " << e->name << " actual=" << got << " analytic=" << e->want;
                if (single_roi)
                    ASSERT_TRUE (agrees_gt (got, general[(int)e->f][0], 1e12)) << w << "x" << h << "x" << d << " at (" << sx << ", " << sy << ", " << sz
                        << ") " << e->name << " whole-volume=" << got << " general path=" << general[(int)e->f][0];
            }
        }
}

// A lone voxel's 0.5-isolevel surface is the octahedron whose six vertices sit half a lattice step
// out along each axis: volume 4/3 * d^3 = 1/6, and the octahedron is its own hull. Its eight faces
// are equilateral triangles of side sqrt(1/2), area sqrt 3 in all; on a grid of sx x sy x sz voxels
// each face spans half-steps along all three axes, area sqrt(sx^2 sy^2 + sy^2 sz^2 + sx^2 sz^2)/8.
void test_3d_morphology_single_voxel_mesh_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_single_voxel_mesh");

    double mesh_volume = 0., hull_volume = 0.;
    calculate_3d_morphology_on_cloud ({ Pixel3(7, 11, 5, 1000) }, mesh_volume, false, &hull_volume);
    if (::testing::Test::HasFatalFailure())
        return;

    ASSERT_TRUE (agrees_gt (mesh_volume, 1.0 / 6.0, 1e12)) << "3MESH_VOLUME actual=" << mesh_volume;
    ASSERT_TRUE (agrees_gt (hull_volume, 1.0 / 6.0, 1e12)) << "3VOLUME_CONVEXHULL actual=" << hull_volume;

    const double grids[][3] = { {1., 1., 1.}, {1.3, 0.8, 2.5} };
    for (const auto& g : grids)
    {
        const double sx = g[0], sy = g[1], sz = g[2];
        std::vector<std::vector<double>> fvals;
        calculate_3d_morphology_fvals_on_cloud ({ Pixel3(7, 11, 5, 1000) }, false, sx, sy, sz, fvals);
        if (::testing::Test::HasFatalFailure())
            return;

        const double area = fvals[(int)Nyxus::Feature3D::AREA][0],
            want = std::sqrt (sx * sx * sy * sy + sy * sy * sz * sz + sx * sx * sz * sz);
        ASSERT_TRUE (agrees_gt (area, want, 1e12)) << "3AREA at (" << sx << ", " << sy << ", " << sz << ") actual=" << area << " analytic=" << want;
    }
}

// Shared by the general-path and whole-volume tests below: the bevelled-box closed form for both the
// mesh volume and the hull volume.
static void assert_3d_morphology_boxes_match_closed_form (bool single_roi)
{
    const int boxes[][3] = { {1,1,1}, {1,4,9}, {2,2,2}, {3,5,2}, {4,5,6}, {5,7,11}, {8,8,8} };

    for (const auto& b : boxes)
    {
        const int w = b[0], h = b[1], d = b[2];

        double mesh_volume = 0., hull_volume = 0.;
        calculate_3d_morphology_on_cloud (morphology_3d_box_cloud (w, h, d, 3, 3, 3), mesh_volume, single_roi, &hull_volume);
        if (::testing::Test::HasFatalFailure())
            return;

        const double want = morphology_3d_bevelled_box_volume (w, h, d);
        ASSERT_TRUE (agrees_gt (mesh_volume, want, 1e12))
            << w << "x" << h << "x" << d << " 3MESH_VOLUME actual=" << mesh_volume << " analytic=" << want;
        ASSERT_TRUE (agrees_gt (hull_volume, want, 1e12))
            << w << "x" << h << "x" << d << " 3VOLUME_CONVEXHULL actual=" << hull_volume << " analytic=" << want;
    }
}

// The general path: marching cubes over the box's voxels, integrated triangle by triangle, and hulled.
void test_3d_morphology_box_mesh_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_box_mesh");
    assert_3d_morphology_boxes_match_closed_form (false);
}

// The whole-volume (SINGLEROI) branch evaluates the bevelled-box closed form from the bounding box
// in place of meshing every voxel. Asserting it against the same closed form, box for box, holds it
// to the values the general path produces above.
void test_3d_morphology_box_mesh_singleroi_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_box_mesh_singleroi");
    assert_3d_morphology_boxes_match_closed_form (true);
}

// The general path: the marching-cubes facets' areas, each on the grid, summed over the box's surface
void test_3d_morphology_box_area_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_box_area");
    assert_3d_morphology_box_areas_match_closed_form (false, { Nyxus::Feature3D::AREA, Nyxus::Feature3D::AREA_2_VOLUME, Nyxus::Feature3D::COMPACTNESS1, Nyxus::Feature3D::COMPACTNESS2, Nyxus::Feature3D::SPHERICAL_DISPROPORTION, Nyxus::Feature3D::SPHERICITY });
}

// The whole-volume (SINGLEROI) branch evaluates the same closed form from the bounding box, held to
// the closed form above and to the general path's values, box for box and grid for grid
void test_3d_morphology_box_area_singleroi_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_box_area_singleroi");
    assert_3d_morphology_box_areas_match_closed_form (true, { Nyxus::Feature3D::AREA, Nyxus::Feature3D::AREA_2_VOLUME, Nyxus::Feature3D::COMPACTNESS1, Nyxus::Feature3D::COMPACTNESS2, Nyxus::Feature3D::SPHERICAL_DISPROPORTION, Nyxus::Feature3D::SPHERICITY });
}

// 3VOLUME_CONVEXHULL is the volume of the convex hull of the mesh vertices. Every vertex is an
// in-ROI voxel moved half a step towards an out-of-ROI neighbour, so on a lattice solid whose extreme
// voxels are known the hull is exact: a w x h x d box gives the bevelled box above, the octahedron
// |x|+|y|+|z| <= R gives the octahedron of radius R + 1/2, 4/3 (R + 1/2)^3, and the rhombic prism
// |x|+|y| <= R, |z| <= H gives a prism of rhombus radius R + 1/2 and height 2H capped at each end by a
// frustum of height 1/2 narrowing to radius R. Every hull face carries many exactly coplanar vertices,
// which is the case a quickhull decides by its eps: a coplanar point taken for an outside one leaves
// zero-area facets behind, and the signed sum over the facets then misses the hull, by an amount that
// follows the hash-set iteration order and so differs between standard libraries. The solids sit far
// from the origin because that is where the facet plane equation's rounding is largest.
void test_3d_morphology_lattice_hull_volume_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_lattice_hull_volume");

    struct Solid { const char* name; std::vector<Pixel3> cloud; double want; };
    std::vector<Solid> solids;

    const int boxes[][3] = { {2,2,2}, {3,5,2}, {5,7,11}, {8,8,8} };
    for (const auto& b : boxes)
        solids.push_back ({ "box", morphology_3d_box_cloud (b[0], b[1], b[2], 500, 700, 300),
            morphology_3d_bevelled_box_volume (b[0], b[1], b[2]) });

    for (int R : { 3, 8, 15 })
    {
        const double r = R + 0.5;
        Solid s { "octahedron", {}, 4. / 3. * r * r * r };
        for (int x = -R; x <= R; x++)
            for (int y = -R; y <= R; y++)
                for (int z = -R; z <= R; z++)
                    if (std::abs(x) + std::abs(y) + std::abs(z) <= R)
                        s.cloud.push_back (Pixel3(x + 900, y + 600, z + 400, 1000));
        solids.push_back (s);
    }

    for (int R : { 4, 12 })
    {
        const int H = R / 2 + 1;
        const double outer = 2. * (R + 0.5) * (R + 0.5),	// rhombus areas at radius R + 1/2 and R
            inner = 2. * double(R) * R;
        Solid s { "rhombic prism", {}, outer * 2. * H + 2. * (0.5 / 3.) * (outer + inner + std::sqrt(outer * inner)) };
        for (int x = -R; x <= R; x++)
            for (int y = -R; y <= R; y++)
                for (int z = -H; z <= H; z++)
                    if (std::abs(x) + std::abs(y) <= R)
                        s.cloud.push_back (Pixel3(x + 800, y + 800, z + 800, 1000));
        solids.push_back (s);
    }

    for (const auto& s : solids)
    {
        double mesh_volume = 0., hull_volume = 0.;
        calculate_3d_morphology_on_cloud (s.cloud, mesh_volume, false, &hull_volume);
        if (::testing::Test::HasFatalFailure())
            return;

        ASSERT_TRUE (agrees_gt (hull_volume, s.want, 1e12)) << "3VOLUME_CONVEXHULL actual=" << hull_volume
            << " analytic=" << s.want << " for a " << s.name << " of " << s.cloud.size() << " voxels";
    }
}

// An ROI one slice thick still has a surface with thickness -- its vertices sit half a step above and
// below the slice -- so it has a hull volume, the bevelled 6 x 4 x 1 slab.
void test_3d_morphology_planar_hull_volume_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_planar_hull_volume");

    double mesh_volume = 0., hull_volume = -1.;
    calculate_3d_morphology_on_cloud (morphology_3d_box_cloud (6, 4, 1, 40, 50, 9), mesh_volume, false, &hull_volume);
    if (::testing::Test::HasFatalFailure())
        return;

    const double want = morphology_3d_bevelled_box_volume (6, 4, 1);
    ASSERT_TRUE (agrees_gt (hull_volume, want, 1e12)) << "3VOLUME_CONVEXHULL of a single-slice ROI actual="
        << hull_volume << " analytic=" << want;
}

// The mask decides the surface, not the intensities. A 7 x 7 x 5 box whose voxels are all 0, and one
// with two of its faces at 0, give the same bevelled box as a uniform one. An all-zero ROI is also the
// refusal path a point set too small to hull takes: it must come back as a value, not a crash.
void test_3d_morphology_zero_intensity_hull_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_zero_intensity_hull");

    const double want = morphology_3d_bevelled_box_volume (7, 7, 5);

    auto all_zero = morphology_3d_box_cloud (7, 7, 5, 20, 30, 40);
    for (auto& v : all_zero)
        v.inten = 0;

    auto two_faces_zero = morphology_3d_box_cloud (7, 7, 5, 20, 30, 40);
    for (auto& v : two_faces_zero)
        if (v.x == 20 || v.z == 44)
            v.inten = 0;

    for (const auto* cloud : { &all_zero, &two_faces_zero })
    {
        double mesh_volume = 0., hull_volume = 0.;
        calculate_3d_morphology_on_cloud (*cloud, mesh_volume, false, &hull_volume);
        if (::testing::Test::HasFatalFailure())
            return;

        const char* which = cloud == &all_zero ? "all voxels at 0" : "two faces at 0";
        ASSERT_TRUE (agrees_gt (mesh_volume, want, 1e12)) << which << ": 3MESH_VOLUME actual=" << mesh_volume;
        ASSERT_TRUE (agrees_gt (hull_volume, want, 1e12)) << which << ": 3VOLUME_CONVEXHULL actual=" << hull_volume;
    }
}

// 3VOXEL_VOLUME is IBSI's volume (voxel counting): the number of voxels times a voxel's volume. A
// count of unit voxels is an integer, and the product with the spacing is one rounding, so both the
// general path and the whole-volume branch are held to exact equality. Non-cubic grids keep a spacing
// applied to the wrong power or left out from passing.
void test_3d_morphology_voxel_volume_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_voxel_volume");

    const int boxes[][3] = { {1,1,1}, {1,4,9}, {3,5,2}, {6,4,5}, {5,7,11} };
    const double grids[][3] = { {1., 1., 1.}, {1.3, 0.8, 2.5} };
    for (bool single_roi : { false, true })
        for (const auto& b : boxes)
            for (const auto& g : grids)
            {
                const auto cloud = morphology_3d_box_cloud (b[0], b[1], b[2], 3, 3, 3);
                std::vector<std::vector<double>> fvals;
                calculate_3d_morphology_fvals_on_cloud (cloud, single_roi, g[0], g[1], g[2], fvals);
                if (::testing::Test::HasFatalFailure())
                    return;

                const double want = double(cloud.size()) * g[0] * g[1] * g[2],
                    got = fvals[(int)Nyxus::Feature3D::VOXEL_VOLUME][0];
                ASSERT_EQ (got, want) << b[0] << "x" << b[1] << "x" << b[2] << " at (" << g[0] << ", " << g[1] << ", " << g[2] << ")"
                    << (single_roi ? " whole-volume" : " general path") << " 3VOXEL_VOLUME";
            }

    // a ragged, non-convex ROI on the general path: its count is not that of any box
    std::vector<Pixel3> ell;
    for (int z = 0; z < 4; z++)
        for (int y = 0; y < 9; y++)
            for (int x = 0; x < 9; x++)
                if ((x < 3 || y < 3) && ! (x == 1 && y == 1))
                    ell.push_back (Pixel3 (x + 10, y + 10, z + 10, 1000));
    std::vector<std::vector<double>> fvals;
    calculate_3d_morphology_fvals_on_cloud (ell, false, 1., 1., 1., fvals);
    if (::testing::Test::HasFatalFailure())
        return;
    ASSERT_EQ (fvals[(int)Nyxus::Feature3D::VOXEL_VOLUME][0], double(ell.size())) << "3VOXEL_VOLUME of the ragged ROI";
}

// The principal axes of a solid w x h x d box. Its voxel centres are a full lattice, so their
// covariance is diagonal: along an axis of L voxels of spacing s the squared deviations sum to
// N s^2 (L^2 - 1) / 12 over the N voxels, and the general path divides by N - 1 (the sample
// covariance). The axis lengths are 4 sqrt of those variances, largest first, and ELONGATION and
// FLATNESS the square roots of their ratios to the largest. A 6 x 4 x 5 box of unit voxels has
// 3MAJOR_AXIS_LEN = 4 sqrt(35/12 * 120/119) = 6.860.
static void morphology_3d_box_axes (int w, int h, int d, double sx, double sy, double sz, double axes[5])
{
    const double n = double(w) * h * d;
    double var[3] = {
        sx * sx * n * (double(w) * w - 1.) / 12. / (n - 1.),
        sy * sy * n * (double(h) * h - 1.) / 12. / (n - 1.),
        sz * sz * n * (double(d) * d - 1.) / 12. / (n - 1.) };
    std::sort (std::begin(var), std::end(var), [](double a, double b) { return a > b; });
    axes[0] = 4. * std::sqrt (var[0]);
    axes[1] = 4. * std::sqrt (var[1]);
    axes[2] = 4. * std::sqrt (var[2]);
    axes[3] = std::sqrt (var[1] / var[0]);
    axes[4] = std::sqrt (var[2] / var[0]);
}

// The whole-volume (SINGLEROI) branch reports the principal axes of the box it takes the ROI to be,
// held to the closed form above and to the general path's values for the same box, box for box and
// grid for grid. The boxes are unequal on every axis, so a branch that reported zeros, sorted the
// variances the wrong way or applied a spacing to the wrong axis misses. A box one voxel thick has a
// zero least axis and zero flatness on both paths. A single voxel has no sample covariance (N - 1 is
// 0) and no axes: both paths report 0 for all five.
void test_3d_morphology_box_axes_singleroi_analytic()
{
    SCOPED_TRACE("ANALYTIC_ORACLE__3d_morphology_box_axes_singleroi");

    const struct { Nyxus::Feature3D f; const char* name; } axes[] = {
        { Nyxus::Feature3D::MAJOR_AXIS_LEN, "3MAJOR_AXIS_LEN" },
        { Nyxus::Feature3D::MINOR_AXIS_LEN, "3MINOR_AXIS_LEN" },
        { Nyxus::Feature3D::LEAST_AXIS_LEN, "3LEAST_AXIS_LEN" },
        { Nyxus::Feature3D::ELONGATION, "3ELONGATION" },
        { Nyxus::Feature3D::FLATNESS, "3FLATNESS" } };

    // the 6 x 4 x 5 box of unit voxels, whose major axis is 4 sqrt(35/12 * 120/119) = 6.860
    {
        std::vector<std::vector<double>> whole;
        calculate_3d_morphology_fvals_on_cloud (morphology_3d_box_cloud (6, 4, 5, 0, 0, 0), true, 1., 1., 1., whole);
        if (::testing::Test::HasFatalFailure())
            return;
        ASSERT_TRUE (agrees_gt (whole[(int)Nyxus::Feature3D::MAJOR_AXIS_LEN][0], 4. * std::sqrt (35. / 12. * 120. / 119.), 1e12))
            << "whole-volume 3MAJOR_AXIS_LEN of the 6x4x5 box";
    }

    const int boxes[][3] = { {1,1,1}, {1,4,9}, {2,2,2}, {3,5,2}, {6,4,5}, {5,7,11}, {8,8,8} };
    const double grids[][3] = { {1., 1., 1.}, {1.3, 0.8, 2.5}, {0.5, 2., 1.} };
    for (const auto& b : boxes)
        for (const auto& g : grids)
        {
            const auto cloud = morphology_3d_box_cloud (b[0], b[1], b[2], 3, 3, 3);
            std::vector<std::vector<double>> whole, general;
            calculate_3d_morphology_fvals_on_cloud (cloud, true, g[0], g[1], g[2], whole);
            if (::testing::Test::HasFatalFailure())
                return;
            calculate_3d_morphology_fvals_on_cloud (cloud, false, g[0], g[1], g[2], general);
            if (::testing::Test::HasFatalFailure())
                return;

            double want[5];
            morphology_3d_box_axes (b[0], b[1], b[2], g[0], g[1], g[2], want);
            const bool one_voxel = cloud.size() == 1;
            for (int k = 0; k < 5; k++)
            {
                const double w = whole[(int)axes[k].f][0], s = general[(int)axes[k].f][0];
                const std::string where = std::to_string(b[0]) + "x" + std::to_string(b[1]) + "x" + std::to_string(b[2])
                    + " at (" + std::to_string(g[0]) + ", " + std::to_string(g[1]) + ", " + std::to_string(g[2]) + ") " + axes[k].name;
                if (one_voxel)
                {
                    ASSERT_EQ (w, 0.) << where << " whole-volume";
                    ASSERT_EQ (s, 0.) << where << " general path";
                    continue;
                }
                // a zero is a zero on both paths; anything else agrees to rounding
                const double tol = want[k] == 0. ? 0. : 1e-12 * want[k];
                ASSERT_NEAR (s, want[k], tol) << where << " general path vs closed form";
                ASSERT_NEAR (w, want[k], tol) << where << " whole-volume vs closed form";
                ASSERT_NEAR (w, s, tol) << where << " whole-volume vs general path";
            }
        }
}
