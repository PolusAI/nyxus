Radial distribution features
============================

Radial distribution features describe how a ROI's intensity is spread between its centre and its
edge. Nyxus picks a centre pixel, divides the ROI into 8 rings that follow its outline and each ring
into 8 octants, and reports, per ring, the share of the ROI's intensity, how the ring's mean
intensity compares with the ROI's, and how unevenly the intensity is spread over the octants. The
definitions are those of CellProfiler's ``MeasureObjectIntensityDistribution``.

.. list-table::
   :widths: 26 74

   * - **Feature codes**
     - ``FRAC_AT_D``, ``MEAN_FRAC`` and ``RADIAL_CV``: three codes, 8 columns each per ROI,
       ``<code>_0`` (innermost ring) to ``<code>_7``. Requesting any one of them computes all three.
   * - **Group**
     - ``*ALL*`` and ``*WHOLESLIDE*``. No other group includes them; request them by name.
   * - **Dimensions**
     - 2D only.
   * - **GPU**
     - No; computed on the CPU in every build.
   * - **Out-of-core**
     - Yes, with or without anisotropy, with the same values as in memory. The memory
       it takes does not grow with the number of pixels: see :ref:`large-images-memory`.
   * - **IBSI**
     - None. IBSI defines no radial distribution features.

.. tip::

   The three codes are CellProfiler's ``RadialDistribution_FracAtD``, ``MeanFrac`` and ``RadialCV``
   at 8 scaled bins, ring :math:`k` being CellProfiler's bin :math:`k + 1` of 8. See
   :ref:`radial-other-tools` for the ROIs on which the two tools differ.


How the features are computed
-----------------------------

Nyxus takes the ROI pixel farthest from the background as the centre and gives every ROI pixel a
radius between 0 and 1 from its distance to the centre and its distance to the background. The radius
selects the pixel's ring, and its direction from the centre its octant.

- **Which pixels:** the ROI's pixels that can be reached from the centre by steps to one of the 8
  neighbours without leaving the ROI. A ROI of several separate fragments is measured on the one that
  holds the centre; the pixels of the others belong to no ring. A pixel of intensity 0 inside the mask
  counts like any other.
- **Background:** every pixel outside the ROI, those of other ROIs and those beyond the image's border
  included.
- **Coordinates:** pixel :math:`(x, y)` is column :math:`x` and row :math:`y` of the image, counted
  from 0, with :math:`y` growing downward. Distances are in pixels, between pixel centres; the
  physical pixel size is not used. Anisotropy (files only) scales each pixel's position by the
  factors before distances and directions are taken (see :ref:`conventions-units`), and the distances
  are then in units of the smaller factor.
- **Distance to the edge:** :math:`e_p`, the straight distance from pixel :math:`p` to the nearest
  background pixel. It is at least 1.
- **Centre:** the ROI pixel :math:`O` with the largest :math:`e_p`. When several pixels share it, the
  topmost of them is the centre, and the leftmost of those in the same row.
- **Distance from the centre:** :math:`c_p`, the length of the shortest path from :math:`O` to
  :math:`p` that stays inside the ROI, made of steps to a horizontal or vertical neighbour, of length
  1, and to a diagonal one, of length :math:`\sqrt{2}`. A path goes around holes and notches.
- **Rings:** pixel :math:`p` has the radius :math:`\rho_p = c_p / (c_p + e_p + 0.001)` and goes to ring
  :math:`k_p = \lfloor 8 \rho_p \rfloor`. The rings follow the ROI's outline: ring 0 holds the centre,
  and ring 7 the pixels at least 7 times as far from the centre as from the background, which a small
  ROI may have none of. The number of rings, 8, is fixed.
- **Octants:** with :math:`\Delta x = x_p - x_O` and :math:`\Delta y = y_p - y_O`, pixel :math:`p` goes
  to octant :math:`j_p = [\Delta y > 0] + 2\,[\Delta x > 0] + 4\,[|\Delta y| > |\Delta x|]`, where
  :math:`[\cdot]` is 1 when the condition holds and 0 otherwise. The centre lies in octant 0.
- **Units:** the three features are dimensionless.
- **Intensity domain:** the features are computed on grey levels (see :ref:`intensity-units`). A
  factor common to all intensities cancels out; an offset does not.
- **ROIs of one intensity** are computed like any other ROI: ``MEAN_FRAC`` is 1 in every ring that
  holds pixels and ``RADIAL_CV`` is 0.
- **No intensity in the rings:** when every pixel of the fragment that holds the centre is 0, as in a
  ROI of intensity 0, there is no share of intensity to report, whatever the other fragments hold.
  ``FRAC_AT_D`` and ``MEAN_FRAC`` are output as the ``--noval`` substitute, 0 by default, and
  ``RADIAL_CV`` is 0.
- **One-pixel ROI:** the pixel is the centre, so ``FRAC_AT_D_0`` and ``MEAN_FRAC_0`` are 1 and the
  other 22 columns are 0.
- **IBSI mode:** ``--ibsi=true`` does not change these features.


Worked example
^^^^^^^^^^^^^^

Take a 47-pixel ROI in a 7 × 9 box at the top-left corner of the image. Every non-zero pixel below
belongs to the ROI, and every zero is background:

.. math::

   \textbf{I} = \begin{bmatrix}
   0&0&3&4&4&3&0&0&0\\
   0&3&5&6&6&5&3&2&0\\
   2&4&6&8&9&7&5&3&0\\
   3&5&7&9&9&8&6&4&2\\
   2&4&6&8&8&7&5&3&2\\
   0&3&4&6&6&5&4&2&0\\
   0&0&2&3&3&0&0&0&0 \end{bmatrix}

The intensities sum to 224. The centre is :math:`O = (3, 3)`, intensity 9: the nearest background
pixels are :math:`\sqrt{13}` away, and no other pixel is as far from the background. The ring and the
octant of each pixel are (· is background):

.. math::

   k = \begin{bmatrix}
   \cdot&\cdot&6&5&6&6&\cdot&\cdot&\cdot\\
   \cdot&5&5&3&4&5&6&6&\cdot\\
   6&5&3&2&2&4&5&6&\cdot\\
   5&3&2&\mathbf{0}&1&3&4&5&6\\
   6&5&3&2&3&4&5&6&6\\
   \cdot&5&5&3&5&5&6&6&\cdot\\
   \cdot&\cdot&6&5&6&\cdot&\cdot&\cdot&\cdot \end{bmatrix}
   \qquad
   j = \begin{bmatrix}
   \cdot&\cdot&4&4&6&6&\cdot&\cdot&\cdot\\
   \cdot&0&4&4&6&2&2&2&\cdot\\
   0&0&0&4&2&2&2&2&\cdot\\
   0&0&0&\mathbf{0}&2&2&2&2&2\\
   1&1&1&5&3&3&3&3&3\\
   \cdot&1&5&5&7&3&3&3&\cdot\\
   \cdot&\cdot&5&5&7&\cdot&\cdot&\cdot&\cdot \end{bmatrix}

The pixel right of the centre is 1 from it and :math:`\sqrt{10}` from the background, so its radius is
:math:`1 / (1 + 3.162 + 0.001) = 0.240` and its ring :math:`\lfloor 1.92 \rfloor = 1`; the one left of
the centre, only :math:`\sqrt{8}` from the background, has the radius 0.261 and is in ring 2. Per ring:

.. list-table::
   :widths: 7 7 8 34 14 14 16
   :header-rows: 1

   * - Ring
     - :math:`n_k`
     - :math:`S_k`
     - Octant means :math:`M_{kj}`, by octant
     - ``FRAC_AT_D``
     - ``MEAN_FRAC``
     - ``RADIAL_CV``
   * - 0
     - 1
     - 9
     - 0: 9
     - 0.04018
     - 1.888
     - 0
   * - 1
     - 1
     - 9
     - 2: 9
     - 0.04018
     - 1.888
     - 0
   * - 2
     - 4
     - 32
     - 0: 7, 2: 9, 4: 8, 5: 8
     - 0.1429
     - 1.679
     - 0.08839
   * - 3
     - 7
     - 45
     - 0: 5.5, 1: 6, 2: 8, 3: 8, 4: 6, 5: 6
     - 0.2009
     - 1.349
     - 0.1545
   * - 4
     - 4
     - 26
     - 2: 6.5, 3: 7, 6: 6
     - 0.1161
     - 1.364
     - 0.06281
   * - 5
     - 15
     - 63
     - 0: 3.333, 1: 3.5, 2: 4.667, 3: 5, 4: 4.5, 5: 3.5, 7: 6
     - 0.2812
     - 0.8812
     - 0.2079
   * - 6
     - 15
     - 40
     - 0: 2, 1: 2, 2: 2.5, 3: 2.75, 4: 3, 5: 2, 6: 3.5, 7: 3
     - 0.1786
     - 0.5595
     - 0.2041
   * - 7
     - 0
     - 0
     - none
     - 0
     - 0
     - 0

For ring 2, ``FRAC_AT_D_2`` is :math:`32/224 = 0.1429` and ``MEAN_FRAC_2`` is
:math:`0.1429 / (4/47) = 1.679`. The 4 octant means have mean 8 and population variance
:math:`2/4 = 0.5`, so ``RADIAL_CV_2`` is :math:`\sqrt{0.5}/8 = 0.08839`.

The *Example* value of each feature in the :ref:`index <radial-index>` is its first column, ring 0.
The test suite runs this example and checks all 24 columns.

.. tab-set::

   .. tab-item:: Python

      .. literalinclude:: ../../examples/radial_worked_example.py
         :language: python
         :start-after: # example-start
         :end-before: # example-end

   .. tab-item:: Command line

      .. code-block:: console

         $ nyxus --features=FRAC_AT_D,MEAN_FRAC,RADIAL_CV \
                 --intDir=int/ --segDir=seg/ --outDir=out/ --outputType=singlecsv


Notation
--------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`I_p`
     - Intensity of ROI pixel :math:`p`, in grey levels.
   * - :math:`O = (x_O, y_O)`
     - The centre pixel.
   * - :math:`e_p,\; c_p`
     - Distance of pixel :math:`p` to the nearest background pixel, and length of the shortest path
       inside the ROI from :math:`O` to :math:`p`.
   * - :math:`k_p,\; j_p`
     - Ring and octant of pixel :math:`p`.
   * - :math:`N,\; S`
     - Number of pixels in the 8 rings, and the sum of their intensities. For a ROI in one piece they
       are the ROI's pixel count and total intensity.
   * - :math:`n_k,\; S_k`
     - Number of pixels in ring :math:`k`, and the sum of their intensities.
   * - :math:`J_k`
     - The octants in which ring :math:`k` has a pixel, :math:`|J_k|` of them.
   * - :math:`M_{kj}`
     - Mean intensity of the pixels in ring :math:`k` and octant :math:`j`.


Settings
--------

Only anisotropy changes the centre, the rings or the octants. The 8 rings and 8 octants are fixed in
the code.

.. list-table::
   :widths: 16 28 26 30
   :header-rows: 1

   * - Setting
     - Command line
     - Python
     - Effect
   * - IBSI mode
     - ``--ibsi=true``
     - ``Nyxus(..., ibsi=True)``
     - No effect on these features.
   * - Not-available value
     - ``--noval=0``
     - not available
     - The output for ``FRAC_AT_D`` and ``MEAN_FRAC`` when the fragment that holds the centre has
       intensity 0.
   * - Image intensity map
     - ``--fpimgdr``, ``--fpimgmin``, ``--fpimgmax``, ``--preserve-hu``
     - ``Nyxus(..., preserve_hu=True)`` and the matching keywords
     - Decide how a file's intensities become grey levels (see :ref:`intensity-units`).
       A map that only scales the intensities changes nothing; one with an offset changes all three
       features.
   * - Anisotropy
     - ``--anisox``, ``--anisoy``
     - ``Nyxus(..., anisotropy_x=..., anisotropy_y=...)``
     - Files only. The pixels are placed at their positions scaled by the factors, so all three
       features change. Equal factors on both axes change nothing.
   * - Memory limit
     - ``--ramLimit``
     - ``set_params(ram_limit=...)``
     - Decides whether a ROI is processed out-of-core, which does not change the values.

All options are listed in the :ref:`cli-reference`.


Output columns
--------------

Each code produces 8 columns, one per ring, named with the code and the ring number:
``FRAC_AT_D_0`` to ``FRAC_AT_D_7``, ``MEAN_FRAC_0`` to ``MEAN_FRAC_7`` and ``RADIAL_CV_0`` to
``RADIAL_CV_7``, 24 in all. Ring 0 is the innermost. The names are the same in CSV, Arrow and Parquet
output and in the tables Python returns. There are no ``_AVE`` columns.


.. _radial-index:

Feature index
-------------

*Validation* names the independent implementation each feature is checked against in the test
suite, with its tolerance; see the :doc:`/featurelist` for what the categories mean.
*Example* is the value on the worked example, for the first column, ring 0.

.. include:: radial_index.inc


Features
--------

.. _feature-frac-at-d:

Fraction of intensity in a ring
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Code: ``FRAC_AT_D`` (columns ``FRAC_AT_D_0`` to ``FRAC_AT_D_7``)
:Range: :math:`[0, 1]`, dimensionless; the 8 columns sum to 1, or are the ``--noval`` substitute when
        the fragment that holds the centre has intensity 0

The share of the intensity that falls in ring :math:`k`.

.. math::

   \mathrm{FRAC\_AT\_D\_}k = \frac{S_k}{S}

.. versionchanged:: 0.13.0+

   A share of the intensity, in rings that follow the ROI's outline. Version 0.13.0 and earlier
   reported a share of the pixels, in rings of equal width around another centre.

**Possible issues.** The rings hold different numbers of pixels, usually more towards the outside,
while the last ring can hold fewer than the one before it, or none. ``FRAC_AT_D`` follows those
numbers even on a ROI of one intensity. ``MEAN_FRAC`` removes that effect.


.. _feature-mean-frac:

Mean intensity of a ring relative to the ROI's
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Code: ``MEAN_FRAC`` (columns ``MEAN_FRAC_0`` to ``MEAN_FRAC_7``)
:Range: :math:`\ge 0`, dimensionless; 1 where the ring is as bright as the ROI, 0 for an empty ring

The ring's share of the intensity divided by its share of the pixels, which is the ring's mean
intensity divided by the mean intensity of all rings.

.. math::

   \mathrm{MEAN\_FRAC\_}k = \frac{S_k / S}{n_k / N} = \frac{S_k / n_k}{S / N}

.. versionchanged:: 0.13.0+

   Relative to the ROI's mean intensity. Version 0.13.0 and earlier reported the ring's mean
   intensity in grey levels.

A ROI that is brighter in the middle has values above 1 in the inner rings and below 1 in the outer
ones.


.. _feature-radial-cv:

Coefficient of variation across the octants of a ring
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Code: ``RADIAL_CV`` (columns ``RADIAL_CV_0`` to ``RADIAL_CV_7``)
:Range: :math:`[0, \sqrt{7}]`, dimensionless

How unevenly ring :math:`k`'s intensity is spread around the centre: the population standard deviation
of the octants' mean intensities divided by their mean. Octants in which the ring has no pixel are
left out.

.. math::

   \mu_k = \frac{1}{|J_k|} \sum_{j \in J_k} M_{kj},
   \qquad
   \sigma_k = \sqrt{\frac{1}{|J_k|} \sum_{j \in J_k} \left(M_{kj} - \mu_k\right)^2},
   \qquad
   \mathrm{RADIAL\_CV\_}k = \frac{\sigma_k}{\mu_k}

A ring with equal means in all its octants reports 0, and so does a ring with pixels in one octant
only, a ring whose intensities are all 0 and an empty ring.

.. versionchanged:: 0.13.0+

   Taken over the mean intensities of the octants that hold pixels. Version 0.13.0 and earlier took
   it over the intensity sums of 8 wedges, empty ones included.

**Possible issues.** Every octant weighs the same, whether the ring has one pixel in it or many.


.. _radial-possible-issues:

Possible issues
---------------

A ROI in several fragments
   Only the fragment that holds the centre is measured. The intensity of the others is not part of
   any ring, nor of the total ``FRAC_AT_D`` divides by.

Small ROIs
   A ROI has pixels in all 8 rings only when it is wide enough. The 47-pixel worked example has none in
   ring 7, and a ROI of 2 pixels side by side has one in ring 0 and one in ring 3. An empty ring
   reports 0 in all three features, as a ring of intensity 0 does.

Ties for the centre
   On a ROI with an even width or an elongated one, several pixels are often equally far from the
   background. The topmost, leftmost one is taken, so a mirrored or rotated ROI can have its centre
   at another of the tied pixels, and other values.

Intensity domain
   An image with negative values given to ``Nyxus.featurize`` is shifted up by its minimum first,
   which changes all three features (see :ref:`intensity-units`).

.. _radial-other-tools:

Other tools
   CellProfiler's ``MeasureObjectIntensityDistribution``, with these objects' own centres and 8 scaled
   bins, computes the same quantities. The two differ in four cases:

   - **Tied centre.** Which of several equally distant pixels CellProfiler takes depends on the size of
     the image around the object.
   - **ROI at the image's border.** CellProfiler does not count the image's border as an edge, so
     the objects that touch it get other distances to the edge. Nyxus counts it.
   - **ROI of intensity 0.** CellProfiler reports NaN for ``FracAtD`` and ``MeanFrac``, Nyxus the
     ``--noval`` substitute.
   - **Precision.** CellProfiler adds up intensities in single precision, so its values differ from
     Nyxus's.


Validation
----------

The three features are validated against CellProfiler 4.2.8: the test suite checks all 24 columns of a
234-pixel ROI with a hole, a deep notch and a second fragment at a relative :math:`10^{-6}`. It also
pins the 24 columns of a 26-pixel ROI with tied centres, compares both ROIs with exhaustive scans of
their distances at several pixel sizes, and checks that the values depend neither on the order the
pixels are read in nor on whether the ROI is processed out-of-core. The worked-example script asserts
the values of the worked example and that the page's formulas reproduce them, the tie rule, the ROIs
of 1 and 2 pixels, the out-of-core values and the whole-slide rings.


References
----------

1. Carpenter AE, Jones TR, Lamprecht MR, et al. *CellProfiler: image analysis software for
   identifying and quantifying cell phenotypes.* Genome Biology. 2006;7(10):R100.
   doi:10.1186/gb-2006-7-10-r100
2. McQuin C, Goodman A, Chernyshev V, et al. *CellProfiler 3.0: next-generation image processing
   for biology.* PLoS Biology. 2018;16(7):e2005970. doi:10.1371/journal.pbio.2005970
