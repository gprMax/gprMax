*******************************
Frequency-domain field monitors
*******************************

Use ``DGTDVolumeDFT`` to sample complex electric and magnetic fields
inside a 3D mesh. Use :doc:`DGTD_output` for time histories or
:doc:`DGTD_NTFF` for fields outside an enclosing surface.

.. _dgtd-volume-dft:

Defining a sampling grid
========================

Add the monitor to the ``DGTDDomain`` or ``SubGridDGTD`` that
contains the observation box. The following grid samples all six
field components at 1 mm intervals.

.. code-block:: python

   region.add(g.DGTDVolumeDFT(
       p1=(0.010, 0.010, 0.010),
       p2=(0.030, 0.030, 0.020),
       shape=(21, 21, 11),
       frequencies=(0.5e9, 1.0e9),
       save_tetrahedra=True,
   ))

Both corners are included. Give global coordinates in metres and a point
count along each axis in x, y, z order. For a slice at z = 15 mm, set
both z coordinates to ``0.015`` and use ``shape=(21, 21, 1)``. Frequencies
are distinct, nonnegative values in Hz up to the temporal Nyquist limit.
Positive frequencies contribute to automatic mesh sizing.

The monitor uses a negative exponential and integrates over time.
A standalone domain samples on the common output clock and a subgrid
uses the Yee clock. Only completed samples contribute. See the
:ref:`transform convention <dgtd-dft-theory>`.

Reading a frequency slice
=========================

For a standalone domain, read ``/volume_dft/volume1``. Further requests
are numbered in declaration order. For a single subgrid, prepend
``/dgtd``. For several subgrids, prepend ``/dgtd/<id>``.

For this grid, z index 5 selects the 15 mm plane and frequency
index 1 selects 1.0 GHz. Mask invalid points before plotting.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("model.h5", "r") as h5:
       volume = h5["volume_dft/volume1"]
       x, y, z = (volume[axis][:] for axis in "xyz")
       frequency = volume["frequency"][1]
       ez = volume["Ez"][1, :, :, 5]
       amplitude = np.ma.array(np.abs(ez), mask=~volume["valid"][:, :, 5])

* ``x``, ``y`` and ``z`` are one-dimensional axes in metres.
  ``frequency`` contains the requested bins in Hz, in the supplied order.
* ``Ex``, ``Ey``, ``Ez``, ``Hx``, ``Hy`` and ``Hz`` have axes
  ``(frequency, x, y, z)``. Their ``Units`` attributes are ``V s/m``
  and ``A s/m`` for electric and magnetic spectra respectively.
* ``valid`` and ``element_id`` have axes ``(x, y, z)``. Points outside
  the physical mesh, inside auxiliary guides or touching PML elements
  have ``valid=False``, element ID −1 and NaN spectra.
* The group attributes ``TimeOrigin``, ``SampleInterval`` and
  ``LastSampleTime`` use seconds. ``SampleCount`` gives :math:`N`.
  ``ComponentOrder``, ``AxisOrder``, ``ReceiverTrace`` and
  ``ForwardTransformKernel`` describe the sampling conventions.

Shared faces and element data
=============================

By default, a point on a shared face takes the trace of the lowest
numbered containing tetrahedron. ``element_id`` stores its zero-based ID.
With ``DGTDSolver(receiver_trace="average")``, multi-element averages
use equal weights and ID −2. The ``traces`` subgroup lists each
contribution by ``point_index`` (flattened in C order), ``element_id`` and
``weight``. An average across a material jump or a wall is invalid.

Set ``save_tetrahedra=True`` to keep discontinuities for further analysis.
The ``tetrahedra`` group stores each physical element separately, including
elements between sample points. The selection excludes PML and auxiliary
elements and conservatively covers curved elements at the box boundary.
The six spectra have axes ``(frequency, element, node)``. Use
``element_id``, ``barycentric`` and ``coordinates`` to locate each field
node. ``field_order`` gives the degree of each element.
``geometry_barycentric``, ``geometry_nodes`` and the ``GeometryOrder``
attribute describe the element map even when the geometry and field
orders differ. Physical node coordinates are in metres.

To try this monitor in the :ref:`PEC sphere model <dgtd-sphere>`,
insert it before ``scene.add(region)``. Adjust the sampling box to
lie in the physical region around the sphere. For example, choose
``p1=(0.061, 0.061, 0.061)``, ``p2=(0.101, 0.101, 0.101)`` and
``shape=(41, 41, 41)``. Use ``frequencies=(3.5e9,)`` and inspect
``valid`` on the centre slice at z index 20. The interior of the PEC sphere is
excluded from the field mesh.
