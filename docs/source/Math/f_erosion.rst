Erosion features
================

Erosion features count how many times a binary mask can be eroded with a small cross-shaped
structuring element before nothing of it is left. ``EROSIONS_2_VANISH`` erodes the ROI's mask, so
thick, compact ROIs survive more erosions than thin or ragged ones and the count is a rough measure
of the ROI's thickness in pixels. ``EROSIONS_2_VANISH_COMPLEMENT`` erodes the pixels of the ROI's
convex hull that are not ROI pixels, its concavities and holes, and so measures how deep they are.

.. list-table::
   :widths: 26 74

   * - **Feature codes**
     - ``EROSIONS_2_VANISH`` and ``EROSIONS_2_VANISH_COMPLEMENT``, one value per ROI.
   * - **Group**
     - ``*ALL_MORPHOLOGY*``; ``*ALL*`` includes it.
   * - **Dimensions**
     - 2D only. There is no 3D erosion family.
   * - **GPU**
     - ``EROSIONS_2_VANISH`` only, in GPU builds with ``--useGpu=true``, for ROIs computed in memory
       with a label image, and only when a moment feature is in the same run: without one every ROI
       reports 0 (see :doc:`/gpu`), a known defect (`#520 <https://github.com/PolusAI/nyxus/issues/520>`__).
       The GPU uses the same structuring element, the same border and the same cap.
       ``EROSIONS_2_VANISH_COMPLEMENT`` is always computed on the CPU.
   * - **Out-of-core**
     - Yes, with the same values as in memory.
   * - **IBSI**
     - Neither feature has an IBSI identifier; IBSI defines no erosion count.


How the features are computed
-----------------------------

Nyxus copies the ROI's mask into a binary image the size of the ROI's tight bounding box: 1 at
every ROI pixel, 0 elsewhere. It counts the erosions of this image until no pixel is left.

- **Which pixels:** the ROI's pixels, as a set. Their intensities are not used, so a ROI of a single
  intensity gets the same values as the same shape with varying intensities.
- **Structuring element:** the 3 × 3 cross, the pixel and its 4 neighbours above, below, left and
  right. A pixel stays set only if all five pixels under the cross are set (a 4-connected
  erosion).
- **Border:** everything outside the bounding box is background, as if the box were padded with
  zeros. Every pixel of the box can erode, so the ROI erodes from all sides alike and the value
  does not depend on its orientation.
- **Count:** the number of erosions after which no pixel is left, the erosion that removes the
  last pixel included. A single pixel vanishes after one erosion.
- **Complement:** the hull pixels are the pixel centres inside the convex hull of the ROI's pixel
  centres or on its edges, the pixels ``CONVEX_HULL_AREA`` counts. The complement is the hull
  pixels that are not ROI pixels, and it is eroded and counted the same way. It is empty, and the
  value 0, when the ROI holds every pixel of its hull, as a filled rectangle or a disk does.
- **Cap:** a count above 1000 is reported as 1000. Only a ROI more than 2000 pixels thick reaches it.
- **Units:** a count of erosions, dimensionless. It does not depend on the pixel size, the
  intensities or their units, or ``--coarseGrayDepth``.

Eroding :math:`k` times with the cross removes exactly the pixels whose city-block distance to the
nearest background pixel is at most :math:`k`, so the count is the largest such distance over the
image. Nyxus computes it that way, in two passes over the image rather than one pass per erosion.
``scipy.ndimage.binary_erosion`` and ``skimage.morphology.erosion`` reproduce both values when
they are given the cross as structuring element, the mask padded with one pixel of background,
and the erosions are counted until nothing is left.


Worked example
^^^^^^^^^^^^^^

Take an irregular ROI of 46 pixels in an 8 × 9 box, with one hole:

.. math::

   \textbf{M} = \begin{bmatrix}
   0&0&1&1&1&0&0&0&0\\
   0&1&1&1&1&1&0&0&0\\
   1&1&1&1&1&1&1&0&0\\
   1&1&1&1&1&1&1&1&0\\
   1&1&1&0&1&1&1&1&1\\
   0&1&1&1&1&1&1&1&1\\
   0&0&1&1&1&1&1&0&0\\
   0&0&0&1&1&0&0&0&0 \end{bmatrix}

The first erosion leaves 23 pixels, the second 4 and the third none, so ``EROSIONS_2_VANISH`` is 3.
The ROI's convex hull holds 47 pixels: the ROI's 46 and the hole. The complement is the hole, one
pixel, which the first erosion removes, so ``EROSIONS_2_VANISH_COMPLEMENT`` is 1.

The *Example* value of each feature in the :ref:`index <erosion-index>` is what Nyxus returns for
this ROI. The test suite runs this example and checks every one of them.

.. tab-set::

   .. tab-item:: Python

      .. literalinclude:: ../../examples/erosion_worked_example.py
         :language: python
         :start-after: # example-start
         :end-before: # example-end

   .. tab-item:: Command line

      .. code-block:: console

         $ nyxus --features=EROSIONS_2_VANISH,EROSIONS_2_VANISH_COMPLEMENT \
                 --intDir=int/ --segDir=seg/ --outDir=out/ --outputType=singlecsv


Notation
--------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`M_k(p)`
     - Binary image after :math:`k` erosions, at pixel :math:`p`; :math:`M_0` is 1 at the eroded
       pixels and 0 everywhere else, outside the bounding box included.
   * - :math:`B`
     - The cross, :math:`\{(0,0), (-1,0), (1,0), (0,-1), (0,1)\}`.
   * - :math:`R`
     - The ROI's pixels.
   * - :math:`H`
     - The hull pixels: the pixel centres inside or on the convex hull of the centres of :math:`R`.
   * - :math:`K`
     - The cap, 1000.


Settings
--------

The erosion features have no settings of their own. The structuring element and the cap of 1000
are fixed. ``--ibsi``, ``--coarseGrayDepth`` and the intensity map options do not change them.
Anisotropy (``--anisox``, ``--anisoy``; files only) resamples the ROI before it is eroded, so it
changes the values (see :ref:`conventions-units`). ``--useGpu`` moves the ``EROSIONS_2_VANISH``
computation to the GPU (see :ref:`erosion-possible-issues`). All options are listed in the
:ref:`cli-reference`.

In whole-slide mode (``--segDir`` equal to ``--intDir`` without ``--intSegMapFile``, or
``featurize_files(..., single_roi=True)`` in Python) the ROI is the whole image, background included, so
``EROSIONS_2_VANISH`` is the image's smaller side halved, rounded up: 5 for a 10 × 10 image, 10 for
a 20 × 40 image. The image is its own hull, so ``EROSIONS_2_VANISH_COMPLEMENT`` is 0.


Output columns
--------------

Each feature produces one column, named with its code: ``EROSIONS_2_VANISH`` and
``EROSIONS_2_VANISH_COMPLEMENT``. There are no ``_AVE`` columns.


.. _erosion-index:

Feature index
-------------

*Validation* names the independent implementation each feature is checked against in the test
suite, with its tolerance; see the :doc:`/featurelist` for what the categories mean.
*Example* is the value on the worked example.

.. include:: erosion_index.inc


Features
--------

.. _feature-erosions-2-vanish:

Erosions to vanish
^^^^^^^^^^^^^^^^^^

:Code: ``EROSIONS_2_VANISH``
:Range: integers 1 to 1000, dimensionless; 0 on the GPU when no moment feature is in the run (see
        :ref:`erosion-possible-issues`)

The number of erosions with the 3 × 3 cross after which no pixel of the ROI's mask is left.
Larger values mean a thicker ROI.

.. math::

   M_{k+1}(p) = \min_{b \in B} M_k(p + b), \qquad M_0 = \mathbf{1}_R

.. math::

   \mathrm{EROSIONS\_2\_VANISH} = \min\left(\min\{\, k \ge 1 : M_k(p) = 0 \;\; \forall p \,\},\; K\right)

**Relations.** The value is the largest city-block distance from a ROI pixel to the nearest pixel
outside the ROI. A filled :math:`h \times w` rectangle gives :math:`\lceil \min(h, w) / 2 \rceil`:
1 for a single pixel or a 2 × 5 rectangle, 4 for a 7 × 9 rectangle. Digital disks of radius 3, 6,
10 and 20 give 4, 7, 11 and 21.


.. _feature-erosions-2-vanish-complement:

Erosions to vanish, complement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Code: ``EROSIONS_2_VANISH_COMPLEMENT``
:Range: integers 0 to 1000, dimensionless

The number of erosions with the 3 × 3 cross after which no pixel of the ROI's convex hull that is
not a ROI pixel is left. Larger values mean deeper concavities or larger holes.

.. math::

   \mathrm{EROSIONS\_2\_VANISH\_COMPLEMENT} = \text{the count above, with } M_0 = \mathbf{1}_{H \setminus R}

and 0 when :math:`H \setminus R` is empty.

**Relations.** The complement holds ``CONVEX_HULL_AREA`` minus the ROI's pixel count pixels. A
U-shaped ROI, a 10 × 13 rectangle with a 7 × 7 notch cut into one long side, gives 4: its
complement is the notch. A ROI with no concavity and no hole, such as a filled rectangle or a disk,
gives 0.


.. _erosion-possible-issues:

Possible issues
---------------

Erosion on the GPU needs a moment feature
   In GPU builds with ``--useGpu=true``, ``EROSIONS_2_VANISH`` is 0 for every ROI unless a moment
   feature is in the same run, a known defect (`#520 <https://github.com/PolusAI/nyxus/issues/520>`__).
   ``EROSIONS_2_VANISH_COMPLEMENT`` is computed on the CPU and is not affected.

The complement costs a convex hull
   ``EROSIONS_2_VANISH_COMPLEMENT`` needs the ROI's convex hull. When no hull feature is requested,
   the erosion features build it themselves, so requesting only ``EROSIONS_2_VANISH`` still pays
   for it.


Validation
----------

Both features are vetted against scikit-image 0.26.0 (``skimage.morphology.erosion`` with the cross
``diamond(1)`` on the mask padded with background, counting every erosion until nothing is left;
the complement from ``convex_hull_image(offset_coordinates=False)``) on two ROIs, and agree
exactly. On the test suite's 26-pixel shape ``EROSIONS_2_VANISH`` is 2 and
``EROSIONS_2_VANISH_COMPLEMENT`` 1; on an 11 × 11 square with a disk of radius 4 bitten out of one
edge they are 4 and 3. The 3 × 3 square as structuring element gives 1, 3 and 2 instead, so the
agreement confirms the cross as well as the count. Out-of-core results are checked against
in-memory results of the same build, and the GPU's against the CPU's in GPU builds. The Nyxus
values quoted on this page, including the whole-slide values, are pinned by the worked-example
script; the per-erosion pixel counts quoted beside them are not.


References
----------

1. Soille P. *Morphological Image Analysis: Principles and Applications.* 2nd ed. Springer; 2003.
   doi:10.1007/978-3-662-05088-0
2. ISO 9276-6:2008. *Representation of results of particle size analysis — Part 6: Descriptive and
   quantitative representation of particle shape and morphology.*
3. Virtanen P, et al. *SciPy 1.0: fundamental algorithms for scientific computing in Python.*
   Nature Methods. 2020;17:261–272. (``scipy.ndimage.binary_erosion``)
4. van der Walt S, et al. *scikit-image: image processing in Python.* PeerJ. 2014;2:e453.
