Image quality features
======================

Image quality features measure focus, sharpness and saturation, for example to find blurred or
overexposed fields of view before analysis. They are 2D features, computed per ROI on the ROI's
bounding box with pixels outside the ROI set to 0 (``POWER_SPECTRUM_SLOPE`` sets them to the mean of
the ROI's pixels, as CellProfiler does, and the saturations count the ROI's pixels only). In whole-image mode (the intensity directory
given as the label directory, without ``--intSegMapFile``) the ROI is the whole image plus one row and one column of 0
(``POWER_SPECTRUM_SLOPE`` gives them the image's mean, and the saturations leave them out), a known defect (`#493 <https://github.com/PolusAI/nyxus/issues/493>`__; see
:ref:`imq-possible-issues`).

The group is ``*ALL_IMQ*``. It is not part of ``*ALL*``, and image quality features cannot be
requested in the same run as other features. The ``ImageQuality`` class refuses other feature
names wherever they are in the list. A name prefixed with ``-`` removes that feature or the group,
for example ``["*ALL_IMQ*", "-SHARPNESS"]``.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Feature code
     - Description
   * - ``FOCUS_SCORE``
     - Variance of the Laplacian of the image (3×3 kernel). Higher values mean a sharper image.
       In squared grey levels, 0 or more.
   * - ``LOCAL_FOCUS_SCORE``
     - Mean of ``FOCUS_SCORE`` over a 2×2 grid of equal, non-overlapping tiles. When a side of the
       bounding box is shorter than 2 pixels the value is the ``--noval`` substitute.
   * - ``POWER_SPECTRUM_SLOPE``
     - Slope of a straight-line fit of log power against log frequency radius, computed from the
       image's Fourier transform, as CellProfiler's ``PowerLogLogSlope``. It falls as an image is
       blurred. 0 when the shorter side of the bounding box is under 32 pixels.
   * - ``MAX_SATURATION``
     - Fraction of the ROI's pixels at their maximum grey level, from 0 to 1.
   * - ``MIN_SATURATION``
     - Fraction of the ROI's pixels at their minimum grey level, from 0 to 1.
   * - ``SHARPNESS``
     - Fraction of edge pixels that are sharp, from the differences of a 3×3 median-filtered image,
       combined over the rows and the columns (the DOM measure of Kumar et al.). From 0 to
       :math:`\sqrt{2}`. Noise raises it, and on dim or very blurred
       images it can rise with blur, so compare it only between images of similar content.

:doc:`Math/f_image_quality` gives the formulas, a worked example and the cases that need care,
such as small bounding boxes and ROIs processed out of core.

The features have no settings of their own. Values are computed on grey levels, so for
floating-point images they depend on ``--fpimgdr`` (see :ref:`intensity-units`).

Command line:

.. code-block:: bash

   nyxus --features="*ALL_IMQ*" --intDir=/data/int --segDir=/data/int --outDir=/data/out --outputType=singlecsv

Python, with the ``ImageQuality`` class:

.. literalinclude:: ../examples/image_quality.py
   :language: python
   :start-after: # example-start
   :end-before: # example-end
