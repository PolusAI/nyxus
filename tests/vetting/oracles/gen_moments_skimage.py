"""OFFLINE golden generator for the scikit-image moments goldens in test_2d_moments_skimage.h (SPEC 6.4),
the Hu invariants h5/h6 and the distance-weighted moments included.

Context. Nyxus's calcHu_imp had two formula defects (both also present in the _nt and CUDA
twins, fixed together):
  - h5: the second bracket computed (3*(eta30+eta12))^2 == 9*(eta30+eta12)^2 instead of
    Hu's 3*(eta30+eta12)^2.
  - h6: a precedence error left "+eta03" outside the product -- 4*eta11*(eta30+eta12)*eta21 + eta03
    instead of 4*eta11*(eta30+eta12)*(eta21+eta03) -- so the stray raw eta03 dominated h6.
    (Tell-tale in the old pinned goldens: IMOM_HU6 == IMOM_NCM_03, WEIGHTED_HU_M6 ==
    WT_NORM_CTR_MOM_03, IMOM_WHU6 == IMOM_WNCM_03.)

This generator:
  A. Rebuilds the pinned 48x40 rectangle fixture of test_2d_moments_common.h, recomputes every
     moment family with scikit-image in Nyxus's coordinate convention, verifies all goldens
     UNAFFECTED by the fix still match (validating that the oracle reproduces Nyxus's
     conventions), verifies the OLD h5/h6 goldens equal the buggy formulas (closing the loop
     that they encoded the defect), and prints the corrected goldens.
  B. Emits the 62 distance-weighted moments on the holed disk of test_2d_moments_common.h: scipy's
     exact Euclidean distance transform gives each pixel's distance d to the ROI's contour pixels, and
     scikit-image takes the moments of the weighted image I * ln(1 + d). The same on the 48x40
     rectangle gives the weighted values of test_2d_moments_regression.h.
  C. Emits goldens for a NEW asymmetric right-triangle fixture whose odd-order eta are large
     enough that the buggy h5/h6 formulas fail the gtest tolerance -- the regression-proof
     test the symmetric rectangle cannot provide -- and proves discriminance by printing
     |buggy - correct| against the gtest tolerance.
  D. Emits the normalized RAW moments (NORM_SPAT_MOMENT_pq, IMOM_NRM_pq), for which skimage has
     no native function, and guards that they are distinct from moments_normalized().
  E. Re-verifies EVERY golden pinned in test_2d_moments_skimage.h against this run - all 204,
     three fixtures - rather than a hand-picked subset that silently stops covering new entries.

Provenance: tool=scikit-image, version=0.26.0; scipy 1.17.1 (distance transform); numpy 2.4.6; env=nyxus_mirp (conda);
generator=tests/vetting/oracles/gen_moments_skimage.py. Run offline; CI never invokes it.

Coordinate convention: Nyxus m_pq has p on x, q on y. Arrays here are indexed A[x, y] so
skimage's moments(A)[i, j] lands on i==p, j==q with no transposition (and no h7 sign flip).
"""

import os
import re

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import moments, moments_central, moments_normalized, moments_hu

W, H = 48, 40
REL_TOL = 1e-9  # validation gate against pinned goldens (gtest itself uses 1e-6)


# ---------------------------------------------------------------- fixtures

def rect_shape():
    """Binary 48x40 rectangle, A[x, y] convention."""
    return np.ones((W, H), dtype=np.float64)


def rect_intensity():
    """test_2d_moments_common.h: I(x,y) = 10 + 3x + 5y + (x*y)%7, A[x, y] convention."""
    a = np.zeros((W, H), dtype=np.float64)
    for x in range(W):
        for y in range(H):
            a[x, y] = 10.0 + 3.0 * x + 5.0 * y + float((x * y) % 7)
    return a


WEDGE_W, WEDGE_H = 40, 8

def wedge_shape():
    """Thin right wedge: pixels (x, y) with 0<=x<40, 0<=y<8, 5*y <= x (A[x, y] convention).
    Elongated AND skewed, so the odd-order etas are large (eta30 ~ -0.23) and the buggy
    h5/h6 formulas miss the correct values by ~440x / ~1900x the gtest tolerance -- the
    regression-proof discriminance a symmetric fixture cannot provide. (A compact
    symmetric-ish shape fails: e.g. a 20x20 diagonal half-square discriminates h5 by only
    0.35x the tolerance.)"""
    a = np.zeros((WEDGE_W, WEDGE_H), dtype=np.float64)
    for x in range(WEDGE_W):
        for y in range(WEDGE_H):
            if 5 * y <= x:
                a[x, y] = 1.0
    return a


HOLED_R = 30

def holed_disk():
    """test_2d_moments_common.h: a disk of radius 30 with an off-centre rectangular hole, so no moment
    vanishes by symmetry; I(x,y) = 5 + x + 2y. Returns (mask, intensity), A[x, y] convention."""
    n = 2 * HOLED_R + 1
    x, y = np.mgrid[0:n, 0:n]
    mask = (x - HOLED_R) ** 2 + (y - HOLED_R) ** 2 <= HOLED_R ** 2
    mask &= ~((x >= 25) & (x < 45) & (y >= 22) & (y < 36))
    return mask, np.where(mask, 5.0 + x + 2.0 * y, 0.0)


def contour_distance(mask):
    """Exact distance from every pixel to the nearest contour pixel, a contour pixel being a ROI pixel
    with a 4-neighbour outside the ROI (the image's outside included)."""
    p = np.pad(mask, 1)
    interior = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return distance_transform_edt(~(mask & ~interior))


def weighted_stacks(mask, inten):
    """The moment stacks of the weighted shape and weighted intensity images of a ROI."""
    w = np.log1p(contour_distance(mask))
    return (full_stack(np.where(mask, w, 0.0)), full_stack(np.where(mask, inten * w, 0.0)))


WEIGHTED_ORDERS = {
    "raw": [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)],
    "central": [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)],
}


def weighted_values(mask, inten):
    """{Nyxus feature name: value} for all 62 distance-weighted moments of a ROI."""
    out = {}
    for (m, mu, nu, hu), raw, cen, norm, hun in zip(
            weighted_stacks(mask, inten), ("WEIGHTED_SPAT_MOMENT", "IMOM_WRM"), ("WEIGHTED_CENTRAL_MOMENT", "IMOM_WCM"),
            ("WT_NORM_CTR_MOM", "IMOM_WNCM"), ("WEIGHTED_HU_M", "IMOM_WHU")):
        out.update({f"{raw}_{p}{q}": float(m[p, q]) for p, q in WEIGHTED_ORDERS["raw"]})
        out.update({f"{cen}_{p}{q}": float(mu[p, q]) for p, q in WEIGHTED_ORDERS["central"]})
        out.update({f"{norm}_{p}{q}": float(nu[p, q]) for p, q in WEIGHTED_ORDERS["central"]})
        out.update({f"{hun}{k + 1}": float(hu[k]) for k in range(7)})
    return out


def rect_weighted_values():
    """weighted_values() of the 48x40 rectangle. It is symmetric about both of its axes, so the shape
    moments of odd order in x or y about its centroid, and the Hu invariants made of them, are 0 but for
    rounding, and are given as 0."""
    out = weighted_values(rect_shape().astype(bool), rect_intensity())
    for name in out:
        mm = re.fullmatch(r"(?:WEIGHTED_CENTRAL_MOMENT|WT_NORM_CTR_MOM)_(\d)(\d)", name)
        if (mm and (int(mm[1]) % 2 or int(mm[2]) % 2)) or re.fullmatch(r"WEIGHTED_HU_M[3-7]", name):
            assert abs(out[name]) < 1e-6, (name, out[name])
            out[name] = 0.0
    return out


# ---------------------------------------------------------------- Hu formulas

def hu_correct(nu):
    """Standard Hu invariants (== skimage.measure.moments_hu), from eta indexed nu[p, q]."""
    return moments_hu(nu)


def hu_buggy_h5_h6(nu):
    """The two DEFECTIVE pre-fix Nyxus formulas, for closing the loop on old goldens."""
    _20, _02, _11 = nu[2, 0], nu[0, 2], nu[1, 1]
    _30, _03, _12, _21 = nu[3, 0], nu[0, 3], nu[1, 2], nu[2, 1]
    h5 = (_30 - 3 * _12) * (_30 + _12) * ((_30 + _12) ** 2 - 3 * (_21 + _03) ** 2) + \
         (3 * _21 - _03) * (_21 + _03) * ((3 * (_30 + _12)) ** 2 - (_21 + _03) ** 2)
    h6 = (_20 - _02) * ((_30 + _12) ** 2 - (_21 + _03) ** 2) + \
         (4 * _11 * (_30 + _12) * _21 + _03)
    return h5, h6


def full_stack(a):
    """raw m, central mu, normalized eta (nu[p, q]), Hu -- all in Nyxus convention."""
    m = moments(a, order=3)
    mu = moments_central(a, order=3)
    nu = moments_normalized(mu, order=3)
    hu = hu_correct(np.nan_to_num(nu))
    return m, mu, nu, hu


def norm_raw(m, p, q):
    """Nyxus normRawMom: m_pq / m_00^((p+q)/2 + 1).

    The exponent is skimage's own normalization exponent - moments_normalized() applies exactly
    this to the CENTRAL moments - so the only thing added on top of skimage here is which moment
    matrix it is applied to. Do NOT substitute moments_normalized(): that is a different quantity
    (Nyxus exposes it separately as NORM_CENTRAL_MOMENT_pq / IMOM_NCM_pq).
    """
    return m[p, q] / (m[0, 0] ** ((p + q) / 2.0 + 1.0))


def oracle_value(name, stack_shape, stack_inten):
    """Map a Nyxus feature name to its scikit-image value, or None if this family has no oracle.

    Used to re-verify EVERY pinned golden against a fresh run rather than a hand-picked subset:
    a hand list silently stops covering whatever is added to the tables later.
    """
    m_s, mu_s, nu_s, hu_s = stack_shape
    m_i, mu_i, nu_i, hu_i = stack_inten

    mm = re.fullmatch(r"(HU_M|IMOM_HU)([1-7])", name)
    if mm:
        return (hu_s if mm.group(1) == "HU_M" else hu_i)[int(mm.group(2)) - 1]

    mm = re.fullmatch(r"([A-Z_]+?)_(\d)(\d)", name)
    if not mm:
        return None
    fam, p, q = mm.group(1), int(mm.group(2)), int(mm.group(3))
    table = {
        "SPAT_MOMENT": lambda: m_s[p, q],
        "CENTRAL_MOMENT": lambda: mu_s[p, q],
        "NORM_CENTRAL_MOMENT": lambda: nu_s[p, q],
        "NORM_SPAT_MOMENT": lambda: norm_raw(m_s, p, q),
        "IMOM_RM": lambda: m_i[p, q],
        "IMOM_CM": lambda: mu_i[p, q],
        "IMOM_NCM": lambda: nu_i[p, q],
        "IMOM_NRM": lambda: norm_raw(m_i, p, q),
    }.get(fam)
    return None if table is None else table()


VERIFY_ORDER = 6   # the tables pin moments up to p+q = 6 (CENTRAL_MOMENT_33, IMOM_CM_33, ...)


def high_order_stack(a):
    """Same quantities as full_stack, but to VERIFY_ORDER.

    moments_central(order=N) leaves every entry with p+q > N at zero, so verifying a golden like
    CENTRAL_MOMENT_22 against an order-3 matrix compares it to 0 and "fails" for no reason. Hu is
    still taken from the 4x4 eta block, which is all moments_hu reads.
    """
    m = moments(a, order=VERIFY_ORDER)
    mu = moments_central(a, order=VERIFY_ORDER)
    nu = moments_normalized(mu, order=VERIFY_ORDER)
    hu = hu_correct(np.nan_to_num(nu[:4, :4]))
    return m, mu, nu, hu


def verify_every_pinned_golden(path, shape_arr, inten_arr, wedge_arr, tol=1e-6):
    """Compare every golden pinned in `path` against a fresh oracle value.

    Every table is covered: the ones on the rectangle fixture and the wedge one, which is simply
    the same shape families computed on the other fixture. Families with no skimage counterpart are
    counted and reported, so the coverage is explicit rather than implied.
    """
    stack_shape = high_order_stack(shape_arr)
    stack_inten = high_order_stack(inten_arr)
    stack_wedge = high_order_stack(wedge_arr)
    weighted = weighted_values(*holed_disk())
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"//[^\n]*", "", text)
    ok = True
    checked = skipped_fixture = no_oracle = 0
    for tbl, body in re.findall(r"ref_vals_list<GeomomentGoldenValue>\s+(\w+)\s*\{(.*?)\n\};",
                                text, re.S):
        wedge = "wedge" in tbl
        holed = "weighted" in tbl
        for name, pinned in re.findall(r'\{\s*Nyxus::Feature2D::(\w+)\s*,\s*"\w+"\s*,\s*([-0-9.e+]+)\s*\}',
                                       body):
            skipped_fixture += wedge
            got = (weighted.get(name) if holed
                   else oracle_value(name, stack_wedge, stack_wedge) if wedge
                   else oracle_value(name, stack_shape, stack_inten))
            if got is None:
                no_oracle += 1
                continue
            got = float(np.nan_to_num(got))
            # the weighted tables are asserted relative to each value, however small
            scale = abs(float(pinned)) if holed else max(1.0, abs(float(pinned)), abs(got))
            if abs(got - float(pinned)) > tol * scale:
                print(f"  FAIL {tbl}:{name}: oracle={got!r} pinned={pinned}")
                ok = False
            checked += 1
    print(f"  verified {checked} pinned goldens against this run "
          f"({skipped_fixture} of them on the wedge fixture); "
          f"{no_oracle} with no skimage counterpart")
    return ok


def check(name, got, pinned, tol=REL_TOL):
    scale = max(1.0, abs(pinned), abs(got))
    ok = abs(got - pinned) <= tol * scale
    print(f"  {'OK ' if ok else 'FAIL'} {name}: oracle={got!r} pinned={pinned!r}")
    return ok


def main():
    all_ok = True

    # ---------------------------------------------------------------- A. rectangle fixture
    print("=== A. 48x40 rectangle fixture (test_2d_moments_common.h) ===")
    shp = rect_shape()
    inten = rect_intensity()

    m_s, mu_s, nu_s, hu_s = full_stack(shp)
    m_i, mu_i, nu_i, hu_i = full_stack(inten)

    print("-- validation: goldens UNAFFECTED by the h5/h6 fix (oracle must reproduce them) --")
    # shape: raw + central + eta + Hu 1-4,7 (test_2d_moments_skimage.h)
    for name, got, pinned in [
        ("SPAT_MOMENT_00", m_s[0, 0], 1920.0),
        ("SPAT_MOMENT_10", m_s[1, 0], 45120.0),
        ("SPAT_MOMENT_01", m_s[0, 1], 37440.0),
        ("CENTRAL_MOMENT_20", mu_s[2, 0], 368480.0),
        ("CENTRAL_MOMENT_02", mu_s[0, 2], 255840.0),
        ("NORM_CENTRAL_MOMENT_20", nu_s[2, 0], 0.09995659722222222),
        ("NORM_CENTRAL_MOMENT_02", nu_s[0, 2], 0.06940104166666666),
        ("HU_M1", hu_s[0], 0.16935763888888888),
        ("HU_M2", hu_s[1], 0.0009336419753086421),
        ("HU_M3", hu_s[2], 0.0),
        ("HU_M4", hu_s[3], 0.0),
        ("HU_M6", hu_s[5], 0.0),
        ("HU_M7", hu_s[6], 0.0),  # pinned -2.36e-10 is summation noise; oracle exact 0
        # intensity: raw + central + eta + Hu 1-4 (test_2d_moments_skimage.h)
        ("IMOM_RM_00", m_i[0, 0], 346635.0),
        ("IMOM_RM_10", m_i[1, 0], 9253494.0),
        ("IMOM_CM_20", mu_i[2, 0], 62976163.595638104),
        ("IMOM_CM_03", mu_i[0, 3], -169617579.29906213),
        ("IMOM_CM_30", mu_i[3, 0], -232054083.1110376),
        ("IMOM_NCM_20", nu_i[2, 0], 0.0005241207783805112),
        ("IMOM_NCM_03", nu_i[0, 3], -2.3976723321608506e-06),
        ("IMOM_NCM_30", nu_i[3, 0], -3.280259374880525e-06),
        ("IMOM_HU1", hu_i[0], 0.0008690300706446306),
        ("IMOM_HU2", hu_i[1], 3.7112807351259333e-08),
        ("IMOM_HU3", hu_i[2], 2.6788774435431954e-11),
        ("IMOM_HU4", hu_i[3], 2.8991603200922661e-12),
    ]:
        all_ok &= check(name, got, pinned, tol=1e-6)  # gtest tolerance; noise-level pins

    print("-- validation: OLD h5/h6 goldens equal the BUGGY formulas (they encoded the bug) --")
    b5_i, b6_i = hu_buggy_h5_h6(nu_i)
    all_ok &= check("IMOM_HU5(buggy)", b5_i, -2.1393783155778043e-23, tol=1e-6)
    all_ok &= check("IMOM_HU6(buggy)", b6_i, -2.3976723312959013e-06, tol=1e-6)

    print("-- corrected goldens for test_2d_moments_skimage.h --")
    print(f"  HU_M5    = {hu_s[4]!r}   (was 4.598098572281346e-10 summation noise; oracle exact 0)")
    print(f"  IMOM_HU5 = {hu_i[4]!r}")
    print(f"  IMOM_HU6 = {hu_i[5]!r}")

    # ---------------------------------------------------------------- B. weighted moments
    print("\n=== B. distance-weighted moments on the holed disk: exact distance transform + skimage ===")
    weighted = weighted_values(*holed_disk())
    print("-- paste into moments_2d_skimage_weighted_shape_ref_vals / ..._weighted_intensity_ref_vals --")
    for name, v in weighted.items():
        print('\t{Nyxus::Feature2D::%s, "%s", %r},' % (name, name, v))
    mask, _ = holed_disk()
    print("-- guard: every weighted value is finite and non-zero, so a relative tolerance tests it --")
    ok = all(np.isfinite(v) and v != 0 for v in weighted.values()) and weighted["WEIGHTED_SPAT_MOMENT_00"] > 0
    print(f"  {'OK ' if ok else 'FAIL'} {len(weighted)} values, area={int(mask.sum())}, "
          f"weight sum={weighted['WEIGHTED_SPAT_MOMENT_00']!r}")
    all_ok &= ok
    # on the full rectangle the distance to the outermost ring has a closed form, which the transform meets
    x, y = np.mgrid[0:W, 0:H]
    closed = np.minimum(np.minimum(x, W - 1 - x), np.minimum(y, H - 1 - y)).astype(float)
    same = np.array_equal(contour_distance(rect_shape().astype(bool)), closed)
    print(f"  {'OK ' if same else 'FAIL'} rectangle distances equal min(x, W-1-x, y, H-1-y)")
    all_ok &= same
    print("-- the same on the 48x40 rectangle: the weighted rows of test_2d_moments_regression.h --")
    rect = rect_weighted_values()
    for name, v in rect.items():
        print('\t{Nyxus::Feature2D::%s, "%s", %r},' % (name, name, v))
    all_ok &= check("rectangle WEIGHTED_SPAT_MOMENT_00 (closed form)", rect["WEIGHTED_SPAT_MOMENT_00"],
                    float(np.log1p(closed).sum()), tol=1e-14)
    reg = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                            "test_2d_moments_regression.h"), encoding="utf-8").read()
    pins = {k: float(v) for k, v in re.findall(r'"(\w+)", ([-0-9.e+]+)\}', reg) if k in rect}
    bad = [k for k in rect if k not in pins or abs(pins[k] - rect[k]) > 1e-6 * abs(rect[k])]
    print(f"  {'OK ' if not bad else 'FAIL'} the {len(rect)} weighted values pinned there match {bad or ''}")
    all_ok &= not bad

    # ---------------------------------------------------------------- C. asymmetric wedge
    print(f"\n=== C. thin right-wedge fixture (5*y <= x, {WEDGE_W}x{WEDGE_H}) for the new oracle test ===")
    tri = wedge_shape()
    m_t, mu_t, nu_t, hu_t = full_stack(tri)
    b5_t, b6_t = hu_buggy_h5_h6(nu_t)

    print("-- goldens for test_2d_moments_skimage.h (moments_2d_skimage_wedge_hu_ref_vals) --")
    print(f"  area (SPAT_MOMENT_00)    = {m_t[0, 0]!r}")
    print(f"  SPAT_MOMENT_10           = {m_t[1, 0]!r}")
    print(f"  SPAT_MOMENT_01           = {m_t[0, 1]!r}")
    print(f"  CENTRAL_MOMENT_20        = {mu_t[2, 0]!r}")
    print(f"  CENTRAL_MOMENT_02        = {mu_t[0, 2]!r}")
    print(f"  CENTRAL_MOMENT_11        = {mu_t[1, 1]!r}")
    print(f"  CENTRAL_MOMENT_30        = {mu_t[3, 0]!r}")
    print(f"  CENTRAL_MOMENT_03        = {mu_t[0, 3]!r}")
    print(f"  CENTRAL_MOMENT_21        = {mu_t[2, 1]!r}")
    print(f"  CENTRAL_MOMENT_12        = {mu_t[1, 2]!r}")
    print(f"  NORM_CENTRAL_MOMENT_20   = {nu_t[2, 0]!r}")
    print(f"  NORM_CENTRAL_MOMENT_02   = {nu_t[0, 2]!r}")
    print(f"  NORM_CENTRAL_MOMENT_11   = {nu_t[1, 1]!r}")
    print(f"  NORM_CENTRAL_MOMENT_30   = {nu_t[3, 0]!r}")
    print(f"  NORM_CENTRAL_MOMENT_03   = {nu_t[0, 3]!r}")
    print(f"  NORM_CENTRAL_MOMENT_21   = {nu_t[2, 1]!r}")
    print(f"  NORM_CENTRAL_MOMENT_12   = {nu_t[1, 2]!r}")
    for k in range(7):
        print(f"  HU_M{k + 1}                    = {hu_t[k]!r}")

    print("-- discriminance: |buggy - correct| must exceed the gtest tolerance 1e-6*scale --")
    for name, buggy, correct in [("HU_M5", b5_t, hu_t[4]), ("HU_M6", b6_t, hu_t[5])]:
        scale = max(1.0, abs(buggy), abs(correct))
        tol = 1e-6 * scale
        disc = abs(buggy - correct)
        verdict = "DISCRIMINATES" if disc > 10 * tol else "TOO WEAK"
        print(f"  {name}: correct={correct!r} buggy={buggy!r} |diff|={disc:.3e} tol={tol:.3e} -> {verdict}")
        all_ok &= disc > 10 * tol

    # ------------------------------------------------- D. normalized RAW moments (rectangle)
    print("\n=== D. normalized raw moments: NORM_SPAT_MOMENT_pq / IMOM_NRM_pq ===")
    print("-- paste into moments_2d_skimage_normraw_shape_ref_vals --")
    for p in range(4):
        for q in range(4):
            print('\t{Nyxus::Feature2D::NORM_SPAT_MOMENT_%d%d, "NORM_SPAT_MOMENT_%d%d", %r},'
                  % (p, q, p, q, float(norm_raw(m_s, p, q))))
    print("-- paste into moments_2d_skimage_normraw_intensity_ref_vals --")
    for p in range(4):
        for q in range(4):
            print('\t{Nyxus::Feature2D::IMOM_NRM_%d%d, "IMOM_NRM_%d%d", %r},'
                  % (p, q, p, q, float(norm_raw(m_i, p, q))))

    # the normalization must reproduce the pinned raw moments it is built from, and must NOT be
    # confused with skimage's moments_normalized() - which answers the central-moment question
    print("-- guard: normalized raw != skimage moments_normalized (they are different quantities) --")
    for p, q in [(2, 0), (0, 2)]:
        nr, nc = float(norm_raw(m_s, p, q)), float(nu_s[p, q])
        distinct = abs(nr - nc) > 1e-9 * max(1.0, abs(nc))
        print(f"  p={p} q={q}: norm_raw={nr!r} moments_normalized={nc!r} -> "
              f"{'DISTINCT' if distinct else 'IDENTICAL -- investigate'}")
        all_ok &= distinct

    # ---------------------------------- E. every pinned golden, not a hand-picked subset
    print("\n=== E. re-verify EVERY pinned golden in test_2d_moments_skimage.h ===")
    hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "test_2d_moments_skimage.h")
    all_ok &= verify_every_pinned_golden(hdr, shp, inten, wedge_shape())

    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED -- do not paste goldens'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
