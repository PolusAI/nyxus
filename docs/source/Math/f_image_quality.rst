Image quality features
======================

Image quality features score a whole image, or each ROI, for focus, sharpness and saturation. They
are meant to find blurred, out-of-focus or overexposed fields of view before analysis. The saturations
count the ROI's pixels; the others are computed on the ROI's bounding box as a rectangular image.

.. list-table::
   :widths: 26 74

   * - **Feature codes**
     - 6 features, one value per ROI: ``FOCUS_SCORE``, ``LOCAL_FOCUS_SCORE``,
       ``POWER_SPECTRUM_SLOPE``, ``MAX_SATURATION``, ``MIN_SATURATION`` and ``SHARPNESS``
   * - **Group**
     - ``*ALL_IMQ*``. It is not part of ``*ALL*``, and image quality features cannot be requested
       in the same run as other features.
   * - **Dimensions**
     - 2D only. There is no 3D family.
   * - **GPU**
     - No; computed on the CPU in every build.
   * - **Out-of-core**
     - Partly, with a label image only. ``FOCUS_SCORE``, ``LOCAL_FOCUS_SCORE``,
       ``MAX_SATURATION`` and ``MIN_SATURATION`` have the same values as in memory.
       ``POWER_SPECTRUM_SLOPE`` and ``SHARPNESS`` are not computed out of core, a known defect
       (`#508 <https://github.com/PolusAI/nyxus/issues/508>`__; see :ref:`imq-possible-issues`). In whole-image mode an image too large for memory is refused.
   * - **IBSI**
     - None. IBSI does not define image quality features.

.. tip::

   To detect blur, use ``FOCUS_SCORE``, ``LOCAL_FOCUS_SCORE`` or ``POWER_SPECTRUM_SLOPE``. Use
   ``SHARPNESS`` only to compare images with clear edges and little noise: on dim, noisy or very
   blurred images it can rise with blur (see :ref:`its possible issues <feature-sharpness>`).


How the features are computed
-----------------------------

The focus scores, ``POWER_SPECTRUM_SLOPE`` and ``SHARPNESS`` read one rectangular image, the *image
matrix* :math:`I`, of :math:`H` rows and :math:`W` columns. ``POWER_SPECTRUM_SLOPE`` also reads which
pixels of :math:`I` belong to the ROI. The saturations read the ROI's pixels only.

- **Which pixels:** with a label image, :math:`I` is the ROI's bounding box. Pixels of the box that
  lie outside the mask are set to 0 and take part like any other pixel in the focus scores and
  ``SHARPNESS``; ``POWER_SPECTRUM_SLOPE`` sets them to the mean of the ROI's pixels instead, and the
  saturations do not count them. In whole-image mode, where
  the intensity directory is also given as the label directory without ``--intSegMapFile``, :math:`I` is the whole image plus
  one row of 0 below it and one column of 0 to its right, so a 5 × 5 image is scored as 6 × 6;
  ``POWER_SPECTRUM_SLOPE`` gives that row and column the image's mean instead, and the saturations
  leave them out.
  ``ImageQuality.featurize`` on in-memory arrays uses the bounding box of the mask, with no added
  row or column.
- **Values:** grey levels, as Nyxus stores them. Image quality features are not converted back to
  the image's units (see :ref:`intensity-units`). An integer image without negative values is used
  as it is; an image with negative values is shifted up by its minimum; a floating-point image is
  rescaled to ``0 .. --fpimgdr`` grey levels. ``ImageQuality.featurize`` on in-memory arrays
  converts the array to unsigned 32-bit integers as ``Nyxus.featurize`` does: each image with
  negative values is shifted up by its own minimum, and fractions are truncated.
- **Binning:** none. ``--coarseGrayDepth`` and ``--ibsi`` have no effect.
- **Borders:** each feature has its own rule. The Laplacian and the first and second differences
  treat pixels outside :math:`I` as 0. The median filter of ``SHARPNESS`` repeats the edge pixels.


Worked example
^^^^^^^^^^^^^^

Take the 5 × 5 image of the texture pages, written to a file and read in whole-image mode. Nyxus
adds a row and a column of 0, so the image matrix and its Laplacian (kernel
:math:`[0, 1, 0;\ 1, -4, 1;\ 0, 1, 0]`, 0 outside) are

.. math::

   I = \begin{bmatrix}
   5 & 2 & 5 & 4 & 4 & 0\\
   3 & 3 & 3 & 1 & 3 & 0\\
   2 & 1 & 1 & 1 & 3 & 0\\
   4 & 2 & 2 & 2 & 3 & 0\\
   3 & 5 & 3 & 3 & 2 & 0\\
   0 & 0 & 0 & 0 & 0 & 0 \end{bmatrix},
   \qquad
   \nabla^2 I = \begin{bmatrix}
   -15 & 5 & -11 & -6 & -9 & 4\\
   -2 & -3 & -2 & 7 & -4 & 3\\
   0 & 4 & 3 & 3 & -5 & 3\\
   -9 & 4 & 0 & 1 & -5 & 3\\
   -3 & -12 & -2 & -5 & -2 & 2\\
   3 & 5 & 3 & 3 & 2 & 0 \end{bmatrix}

``FOCUS_SCORE`` is the population variance of the 36 values of :math:`\nabla^2 I`, 27.86.
``LOCAL_FOCUS_SCORE`` cuts :math:`I` into four 3 × 3 tiles, each filtered with 0 outside the tile;
their scores are 42.32, 32.89, 35.06 and 16.77, and their mean is 31.76. The saturations count the
image's own 25 pixels: 3 hold the largest value, 5, so ``MAX_SATURATION`` is 0.12, and 4 the smallest,
1, so ``MIN_SATURATION`` is 0.16. ``POWER_SPECTRUM_SLOPE`` is 0 because the image is narrower than 32
pixels. ``SHARPNESS`` is 0.3786: 7 of the 29 edge pixels
along the columns are sharp and 7 of the 24 along the rows.

The same image as an array, or read with a mask of ones, has no added row and column. It gives
30.12, 22.69, 0.12, 0.16, 0 and 0.2296.

The *Example* value of each feature in the :ref:`index <imq-index>` is what Nyxus returns for the
whole-image run. The test suite runs this example and checks every one of them.

.. tab-set::

   .. tab-item:: Python

      .. literalinclude:: ../../examples/imq_worked_example.py
         :language: python
         :start-after: # example-start
         :end-before: # example-end

   .. tab-item:: Command line

      .. code-block:: console

         $ nyxus --features="*ALL_IMQ*" \
                 --intDir=int/ --segDir=int/ --outDir=out/ --outputType=singlecsv


Notation
--------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`I(r, c)`
     - Grey level of the image matrix at row :math:`r` and column :math:`c`, counted from 0.
       :math:`I(r, c) = 0` outside the matrix, unless a feature says otherwise.
   * - :math:`H,\; W`
     - Number of rows and columns of the image matrix.
   * - :math:`N`
     - Number of pixels of the image matrix, :math:`N = HW`.
   * - :math:`\nabla^2 I`
     - Laplacian of :math:`I`,
       :math:`I(r-1,c) + I(r+1,c) + I(r,c-1) + I(r,c+1) - 4\,I(r,c)`, with 0 outside the matrix.
   * - :math:`\operatorname{Var}`
     - Population variance, dividing by the number of values.
   * - :math:`I_{\min},\; I_{\max}`
     - Smallest and largest grey level of the ROI's pixels.
   * - :math:`n`
     - Number of pixels of the ROI.


Settings
--------

.. list-table::
   :widths: 16 28 26 30
   :header-rows: 1

   * - Setting
     - Command line
     - Python
     - Effect
   * - Undefined value
     - ``--noval=0``
     - none
     - Value of ``LOCAL_FOCUS_SCORE`` when a side of the image matrix is shorter than 2 pixels.
       Python always uses 0.
   * - Image intensity map
     - ``--fpimgdr``, ``--fpimgmin``, ``--fpimgmax``
     - ``ImageQuality(..., dynamic_range=..., min_intensity=..., max_intensity=...)``
     - Decide the grey levels of a floating-point image, and so every feature value. The
       saturations change only where the map merges or splits grey levels at the extremes, for
       example with a small ``--fpimgdr``. ``ImageQuality`` applies ``dynamic_range`` but prints an
       "unexpected keyword argument" warning for it.
   * - Anisotropy
     - ``--anisox``, ``--anisoy``
     - ``ImageQuality(..., anisotropy_x=..., anisotropy_y=...)``
     - None. All six features are computed on the pixels as acquired and do not change.
   * - Memory limit
     - ``--ramLimit``
     - ``ImageQuality(..., ram_limit=...)``
     - With a label image, a ROI whose footprint reaches the limit is processed out of core. In
       whole-image mode, an image that reaches it is refused with an error; in Python the call
       raises ``RuntimeError``.

The features have no parameters: the Laplacian kernel, the 2 × 2 tile grid, the 32-pixel minimum of
``POWER_SPECTRUM_SLOPE`` and every constant of ``SHARPNESS`` are fixed. ``--coarseGrayDepth``,
``--ibsi`` and ``--pixelDistance`` have no effect. All options are listed in the
:ref:`cli-reference`.


Output columns
--------------

Each feature produces one column, named with its code. There are no per-direction columns and no
``_AVE`` columns.

In whole-image mode each image gives one row with ``ROI_label`` 1 and an empty ``mask_image``.
``intensity_image`` holds the path the image was found under, built from the directory as it was
given: relative when the directory is relative, absolute when it is absolute.


.. _imq-index:

Feature index
-------------

*Validation* names the independent implementation each feature is checked against in the test
suite, with the tolerance; see the :doc:`/featurelist` for what the categories mean. *Example* is
the value on the worked example.

.. include:: image_quality_index.inc


Features
--------

.. _feature-focus-score:

Focus score
^^^^^^^^^^^

:Code: ``FOCUS_SCORE``
:Range: :math:`[0, \infty)`, squared grey levels

The variance of the Laplacian, the focus measure of Pech-Pacheco et al. Sharp edges give large
Laplacian values of both signs; blur flattens them. Higher values mean a sharper image.

.. math::

   \mathrm{FOCUS\_SCORE} = \operatorname{Var}\left(\nabla^2 I\right)
   = \frac{1}{N}\sum_{r,c}\left(\nabla^2 I(r,c) - \overline{\nabla^2 I}\right)^2

The variance is taken over the signed Laplacian, not over its magnitude. This equals
``cv2.Laplacian(I, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_CONSTANT).var()``.

**Possible issues.** The zero border makes the edge of the image matrix an edge of the image. A
constant 30 × 30 image of grey level 7 scores 6.098, not 0, and the value grows with the square of
the grey level. Pixels outside the mask, and the row and column that whole-image mode adds, are 0
and add edges of their own: the worked example scores 27.86 in whole-image mode and 30.12 as an
array.


.. _feature-local-focus-score:

Local focus score
^^^^^^^^^^^^^^^^^

:Code: ``LOCAL_FOCUS_SCORE``
:Range: :math:`[0, \infty)`, squared grey levels

The mean focus score of a 2 × 2 grid of equal tiles. Each tile is scored as a separate image, with
0 outside the tile, so the tile borders count as edges.

.. math::

   \mathrm{LOCAL\_FOCUS\_SCORE} = \frac{1}{4}\sum_{t_y = 0}^{1}\sum_{t_x = 0}^{1}
   \operatorname{Var}\left(\nabla^2 T_{t_y t_x}\right)

where :math:`T_{t_y t_x}` holds rows :math:`t_y h` to :math:`t_y h + h - 1` and columns
:math:`t_x w` to :math:`t_x w + w - 1` of :math:`I`, with :math:`h = \lfloor H/2 \rfloor` and
:math:`w = \lfloor W/2 \rfloor`. When :math:`H` or :math:`W` is odd, the last row or column belongs
to no tile. When :math:`h = 0` or :math:`w = 0` the value is the ``--noval`` substitute, 0 by
default.

**Relations.** The tile borders add to every tile score, so the value is usually larger than
``FOCUS_SCORE``: 1404 against 124.0 on the 128 × 128 disk blurred with :math:`\sigma = 1` (see
:ref:`imq-possible-issues`).

**Possible issues.** In whole-image mode the added row and column fall inside the tiles when the
image side is odd, and outside them when it is even. On a 128 × 128 image the value is the same as
with a mask of ones; on the 5 × 5 worked example it is 31.76 against 22.69.


.. _feature-max-saturation:

Maximum saturation
^^^^^^^^^^^^^^^^^^

:Code: ``MAX_SATURATION``
:Range: :math:`(0, 1]`, fraction of pixels

The fraction of the ROI's pixels at their own largest grey level, CellProfiler's ``PercentMaximal``
divided by 100. It is the share of saturated pixels when the image reaches the top of its range, but the
maximum is the observed one, not the largest value of the pixel type.

.. math::

   \mathrm{MAX\_SATURATION} = \frac{\left|\{\text{ROI pixels } (r,c) : I(r,c) = I_{\max}\}\right|}{n}

A constant ROI gives 1.


.. _feature-min-saturation:

Minimum saturation
^^^^^^^^^^^^^^^^^^

:Code: ``MIN_SATURATION``
:Range: :math:`(0, 1]`, fraction of pixels

The fraction of the ROI's pixels at their own smallest grey level, CellProfiler's ``PercentMinimal``
divided by 100.

.. math::

   \mathrm{MIN\_SATURATION} = \frac{\left|\{\text{ROI pixels } (r,c) : I(r,c) = I_{\min}\}\right|}{n}

The two saturations are counted separately, so a constant ROI gives 1 for both. The pixels of the
bounding box outside the mask are not counted: a plus-shaped ROI of 10 pixels in a 4 × 3 box, 4 of them
at its minimum, gives 0.4. A ROI pixel of intensity 0 is counted like any other.


.. _feature-power-spectrum-slope:

Power spectrum slope
^^^^^^^^^^^^^^^^^^^^

:Code: ``POWER_SPECTRUM_SLOPE``
:Range: :math:`(-\infty, \infty)`, dimensionless

The slope of a straight line fitted to log power against log frequency radius, computed from the
image's 2D Fourier transform. It is CellProfiler's power log-log slope (``MeasureImageQuality``,
``PowerLogLogSlope``, which calls ``centrosome.radial_power_spectrum.rps``). Blur removes the high
frequencies, so the slope falls as an image is blurred. The steps are:

1. Set every pixel of :math:`I` that is not a pixel of the ROI to the mean of the ROI's pixels, as
   CellProfiler does with the pixels outside its mask. These are the pixels of the bounding box
   outside the mask, and in whole-image mode the added row and column.
2. Let :math:`L = \lfloor \min(H, W)/8 \rfloor`. The radii fitted are :math:`2, \dots, L - 1`; the
   radius 1 holds the mean and the coefficients that step 5 folds next to it, and the outer radii
   are left out to avoid edge effects. If
   :math:`L < 4`, that is if the shorter side is under 32 pixels, fewer than two radii remain and
   the value is 0.
3. If :math:`I` is constant, the value is 0. Otherwise divide every pixel by :math:`m`, the median
   of :math:`|I(r,c) - \bar{I}|` (the mean of the two middle values when :math:`N` is even). If
   :math:`m = 0`, skip the division: the slope does not depend on the scale. Then subtract the
   mean, giving :math:`x`.
4. Take :math:`X`, the 2D discrete Fourier transform of :math:`x` at its own size
   :math:`H \times W`, without padding.
5. Give the coefficient at row :math:`u` and column :math:`v` the radius
   :math:`\rho(u,v) = \left\lfloor \sqrt{\min(u, H-1-u)^2 + \min(v, W-1-v)^2} \right\rfloor + 1`.
6. Sum per radius :math:`M_\rho = \sum |X(u,v)|` and :math:`P_\rho = \sum |X(u,v)|^2` over the
   coefficients of radius :math:`\rho`.
7. Treat an :math:`M_\rho` of at most :math:`10^{-14}\, n_\rho \lVert x \rVert_2` as 0, with
   :math:`n_\rho` the number of coefficients of radius :math:`\rho`. :math:`\lVert x \rVert_2` is the
   root mean square of the coefficients, and such a radius holds only the rounding of the
   transform, measured at up to :math:`10^{-16}` of it, while one grey level is at least
   :math:`2 / (\text{range} \cdot \sqrt{HW})` of it, above :math:`10^{-14}` on any 16-bit image and on 32-bit images up to :math:`2 \cdot 10^9`
   pixels. CellProfiler's transform gives 0 there on a
   40 × 40 checkerboard, but on a 3000 × 2999 one it fits its own rounding (1.436), where Nyxus
   gives 0.
8. If every :math:`M_\rho` is 0 the value is 0. Otherwise fit
   :math:`\log P_\rho = s \log \rho + c` by least squares over the radii with :math:`M_\rho > 0`.

.. math::

   \mathrm{POWER\_SPECTRUM\_SLOPE} = s

The value is 0 when fewer than two radii are left to fit.

**Possible issues.** Step 5 folds the frequency of row :math:`u` as
:math:`\min(u, H - 1 - u)`, as CellProfiler does, so the rows past the middle sit one radius unit
lower than their frequency :math:`H - u`; the same holds for columns. Step 1 keeps a mask outline
from adding power at every frequency, but in whole-image mode it gives the added row and column the
image's mean, an edge against a dark background (see :ref:`imq-possible-issues`). The power is summed, not averaged, over a ring, and a
larger ring holds more coefficients, so white noise gives a positive slope: 1.087 on a 70 × 45 ROI
of pseudo-random grey levels. A checkerboard has all its power at the highest frequency and none on
the fitted radii, so its slope is 0. Where more than half the pixels sit at the mean, as on a ROI
that covers less than half its box, the median absolute deviation of step 3 is 0. CellProfiler
divides by it: reading a 16-bit image it scales it in single precision and usually keeps a
rounding residue there, so it fits the same slope as Nyxus, but where the residue is 0 by chance,
or the grey levels come as exact floating-point values, it gives 0.


.. _feature-sharpness:

Sharpness
^^^^^^^^^

:Code: ``SHARPNESS``
:Range: :math:`[0, \sqrt{2}]`, dimensionless

The fraction of edge pixels that are sharp, combined over the two axes: the
difference-of-differences-of-medians (DOM) measure of Kumar et al. At a sharp edge the slope of the
image changes within a pixel or two, so the second difference is large next to the contrast of the
edge; blur spreads the change. A higher value means that more of the edges are sharp. The steps are:

1. Median-filter :math:`I` with a 3 × 3 window, repeating the edge pixels: :math:`B`. In the steps below
   :math:`I` and :math:`B` are 0 outside the matrix.
2. Find the edge pixels along the columns. With
   :math:`G(r,c) = \tfrac{1}{2}\left(I(r+1,c) - I(r-1,c)\right)`, the pixel is an edge pixel,
   :math:`E(r,c) = 1`, where :math:`|G(r,c)| / (\max G + 10^{-8}) > 10^{-4}`, and
   :math:`E(r,c) = 0` elsewhere. :math:`\max G` is the signed maximum over the matrix.
3. Take the second difference
   :math:`D(r,c) = |B(r+2,c) - 2B(r,c) + B(r-2,c)|` and the contrast
   :math:`C(r,c) = E(r,c)\,|B(r,c) - B(r-1,c)|`.
4. For :math:`2 \le r \le H-3`, the edge pixel :math:`(r,c)` is sharp when

   .. math::

      \sum_{k=r-2}^{r+1} D(k,c) \;\ge\; 2 \sum_{k=r-2}^{r+1} C(k,c)
      \qquad\text{and}\qquad \sum_{k=r-2}^{r+1} C(k,c) > 0

5. :math:`R_r` is the number of sharp pixels divided by the number of edge pixels plus :math:`10^{-8}`.
6. Repeat steps 2 to 5 along the rows, with :math:`r` and :math:`c` exchanged, giving :math:`R_c`.

.. math::

   \mathrm{SHARPNESS} = \sqrt{R_r^2 + R_c^2}

An axis with fewer than 5 pixels contributes 0, and a constant image gives 0. Multiplying the
grey levels by a constant leaves the value, up to the :math:`10^{-8}` terms.

**Possible issues.** The value does not always fall with blur. Any step above the edge
threshold of step 2 counts alike, however small, and a blurred edge stored in whole grey levels is a staircase of such steps. With
few grey levels to spread over, more blur gives longer stairs and a higher value: the disk of
:ref:`imq-possible-issues` at grey level 30 instead of 255 gives 0.2627 at :math:`\sigma = 4`, 0.3722 at 8
and 0.5188 at 16. Noise counts as edges too, and its edges are sharp: 70 × 45 pseudo-random grey levels
score 0.9104. On a noisy image the value says as much about the noise as about the focus.

Edges of the image matrix at its border are counted in step 5 but never scored, which lowers the value of small
ROIs. The outline of a mask that does not fill its box is a step to 0 and counts as a sharp edge.

The reference implementation, ``pydom``, divides :math:`B` by 255 first. That does not change the
comparison of step 4, but it rounds the sums, and pixels where the two sides are equal can be lost. On a
30 × 24 paraboloid it gives 0.1483 where the exact sums, and Nyxus, give 0.1544.


.. _imq-possible-issues:

Possible issues
---------------

Blur series
   A 128 × 128 disk of grey level 255 and radius 40 on 0, blurred with a Gaussian of
   :math:`\sigma` = 0, 1, 2 and 4 pixels and read in whole-image mode, gives:

   .. list-table::
      :widths: 34 16 16 16 16
      :header-rows: 1

      * - Feature
        - :math:`\sigma = 0`
        - 1
        - 2
        - 4
      * - ``FOCUS_SCORE``
        - 3970
        - 124.0
        - 17.04
        - 2.828
      * - ``POWER_SPECTRUM_SLOPE``
        - −2.362
        - −2.598
        - −3.257
        - −4.341
      * - ``SHARPNESS``
        - 1.414
        - 0.8110
        - 0.5760
        - 0.2746

   All three fall with blur on this disk; ``SHARPNESS`` does not on a dim one (see
   :ref:`feature-sharpness`). The unblurred disk has :math:`\sqrt{2}`, the largest ``SHARPNESS``: every
   one of its edge pixels is sharp.

Whole-image mode adds a row and a column of 0
   In whole-image mode the image matrix is one pixel larger than the image in each direction, a
   known defect (`#493 <https://github.com/PolusAI/nyxus/issues/493>`__), and the extra pixels are 0. The focus scores and ``SHARPNESS`` then see an extra edge. The saturations
   do not count the extra pixels. ``POWER_SPECTRUM_SLOPE`` gives the extra
   pixels the mean of the image rather than 0, which is an edge where the image's border is dark:
   on the blur series it gives −2.362 against −2.394 with a mask of ones on the unblurred disk, and
   −4.341 against −6.400 at :math:`\sigma = 4`. On the worked example the six values are 27.86, 31.76, 0, 0.12, 0.16 and 0.3786;
   with a mask of ones they are 30.12, 22.69, 0, 0.12, 0.16 and 0.2296.

Pixels outside the mask
   With a label image the focus scores, ``SHARPNESS`` and ``POWER_SPECTRUM_SLOPE`` are computed on the
   bounding box. The pixels outside the mask are 0, except for ``POWER_SPECTRUM_SLOPE``, which sets them
   to the mean of the ROI's pixels as CellProfiler does. For ROIs that do not fill their box, the mask
   outline becomes an edge for the focus scores and ``SHARPNESS``. The saturations count the ROI's
   pixels only. On a
   48 × 40 box of pseudo-random grey levels under an inscribed ellipse, ``POWER_SPECTRUM_SLOPE`` is
   1.164, CellProfiler's value; with the pixels outside the ellipse at 0 it would be −2.693.

Out-of-core ROIs
   Out of core, ``POWER_SPECTRUM_SLOPE`` and ``SHARPNESS`` are not computed, and their columns
   hold whatever value happens to be in memory: 0, a tiny number such as :math:`10^{-311}`, or
   anything else; Nyxus does not set them to the ``--noval`` substitute. This is
   a known defect (`#508 <https://github.com/PolusAI/nyxus/issues/508>`__). Discard
   these values, or raise ``--ramLimit`` so that the ROIs fit in memory.

Small images
   ``POWER_SPECTRUM_SLOPE`` is 0 when the shorter side of the image matrix is under 32 pixels, and
   ``SHARPNESS`` when neither side reaches 5 pixels. ``LOCAL_FOCUS_SCORE`` is the ``--noval`` substitute
   when a side is shorter than 2 pixels.

Constant images
   A constant image, as an array or with a mask that fills its box, gives ``MAX_SATURATION`` 1,
   ``MIN_SATURATION`` 1, ``POWER_SPECTRUM_SLOPE`` 0 and ``SHARPNESS`` 0. The focus scores are not
   0, because of the zero border: 6.098 and 11.32 for a 30 × 30 image of grey level 7.

Grey levels, not image units
   The features are computed on stored grey levels. For a floating-point image the values depend
   on ``--fpimgdr``, ``--fpimgmin`` and ``--fpimgmax``; the focus scores scale with the square of
   the grey-level range.


Validation
----------

- ``FOCUS_SCORE`` is checked against OpenCV 4.13.0,
  ``cv2.Laplacian(roi, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_CONSTANT).var()``, to an absolute
  10\ :sup:`-9`.
- ``LOCAL_FOCUS_SCORE`` is checked against the mean of the same OpenCV score over the 2 × 2 tile
  grid, to an absolute 10\ :sup:`-9`, and against a closed form for a single spike in each tile,
  exactly.
- ``MAX_SATURATION`` and ``MIN_SATURATION`` are checked against CellProfiler 4.2.8
  ``MeasureImageQuality`` (``PercentMaximal`` and ``PercentMinimal`` divided by 100) to an absolute
  10\ :sup:`-9`, on a ROI that fills its box, a constant ROI, and a mask narrower than its bounding box
  with CellProfiler's own mask.
- ``POWER_SPECTRUM_SLOPE`` is checked against CellProfiler 4.2.8 ``MeasureImageQuality``
  (``PowerLogLogSlope``) on 70 × 45 and 64 × 45 ROIs of pseudo-random grey levels and a 96 × 80 disk, to an
  absolute 10\ :sup:`-6`, on such ROIs under an inscribed ellipse and under a diagonal band that
  covers 28% of the box, with CellProfiler's own mask (once with a mean that is exact in floating
  point, read by CellProfiler as a 16-bit image), on a ROI whose median absolute deviation is 0, also
  read as 16-bit, and exactly where both give 0: a shorter side under 24 pixels, one of 24, a
  constant ROI and a 40 × 40 checkerboard. CellProfiler stores images in
  single precision, which accounts for the band; its ``rps`` run in double precision agrees with
  Nyxus to 3 × 10\ :sup:`-14`.
- ``SHARPNESS`` is checked against the reference implementation of the DOM measure,
  `pydom <https://github.com/umang-singhal/pydom>`__ 0.1, at its default settings, to an absolute
  10\ :sup:`-9`, on seven ROIs: pseudo-random grey levels, a disk, a constant ROI, an elliptic mask
  with 0 outside, steps near the edge threshold, the small ROI the other image quality tests use, and
  the paraboloid. On the last one ``pydom`` is run without its division by 255.

The out-of-core focus scores and saturations are checked against the in-memory values of the same
build.

Most values quoted on this page are pinned by the worked-example script; the out-of-core value
:math:`10^{-311}`, the slope of −2.693 with the pixels outside the ellipse at 0, CellProfiler's
1.436 on the 3000 × 2999 checkerboard and ``pydom``'s 0.1483 are measured only. The values are Nyxus' own; the focus scores also equal
OpenCV's, the saturations CellProfiler's, the sharpness that of ``pydom`` with exact sums, and the power
spectrum slopes CellProfiler's to 10\ :sup:`-6`.


References
----------

1. Pech-Pacheco JL, Cristóbal G, Chamorro-Martínez J, Fernández-Valdivia J. *Diatom autofocusing in
   brightfield microscopy: a comparative study.* Proceedings of the 15th International Conference
   on Pattern Recognition (ICPR 2000). 2000;3:314–317. doi:10.1109/ICPR.2000.903548
2. Kumar J, Chen F, Doermann D. *Sharpness estimation for document and scene images.* Proceedings
   of the 21st International Conference on Pattern Recognition (ICPR 2012). 2012:3292–3295.
3. Bray MA, Fraser AN, Hasaka TP, Carpenter AE. *Workflow and metrics for image quality control in
   large-scale high-content screens.* Journal of Biomolecular Screening. 2012;17(2):266–274.
   doi:10.1177/1087057111420292 (CellProfiler ``MeasureImageQuality``: saturation and power
   log-log slope)
4. Bluestein L. *A linear filtering approach to the computation of discrete Fourier transform.*
   IEEE Transactions on Audio and Electroacoustics. 1970;18(4):451–455.
   doi:10.1109/TAU.1970.1162132 (the transform at sizes that are not a power of 2)
