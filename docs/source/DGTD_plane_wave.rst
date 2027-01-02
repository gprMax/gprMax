*********************
Plane-wave excitation
*********************

Use ``PlaneWave`` to illuminate a scatterer from a prescribed direction.
The total-field/scattered-field (TF/SF) boundary separates the total field
inside the box from the scattered field outside it. Place the observation
surface in the scattered-field region.

.. _dgtd-scattered-plane-wave:

Defining the incident wave
==========================

The following 3D example illuminates a target centred at (81, 81, 81) mm.
The two corners specify the TF/SF box in metres. The waveform gives
the incident electric field in V/m at the upstream corner.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   region.add(g.PlaneWave(
       p1=(0.045,) * 3, p2=(0.117,) * 3, theta=70, phi=35, psi=90,
       waveform_id="pulse"))

To measure scattering, enclose the injection box with a separate
:ref:`NTFF surface <dgtd-rcs>`. Leave room between that surface and
the :doc:`absorber <DGTD_PML>`.

.. _dgtd-scattering:

Direction and polarization
==========================

Choose one way to specify the direction. Existing FDTD models can keep
the command in the last column. In a ``DGTDDomain`` or a ``SubGridDGTD``,
both forms use the same DGTD source. For angular incidence, DGTD uses
the specified angles directly.

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - ``PlaneWave`` arguments
     - Propagation direction
     - Equivalent FDTD command
   * - ``theta``, ``phi``
     - Polar angle from +z and azimuth from +x towards +y, both in degrees.
     - ``DiscretePlaneWaveAngles``
   * - ``m_vec``
     - Nonzero integer normal. Check the :ref:`spacing convention <dgtd-args-plane-wave>` when moving between grids.
     - ``DiscretePlaneWaveVector``
   * - ``axis``
     - Use ``"x"``, ``"y"`` or ``"z"`` for propagation along +x, +y or +z. The source reads the background from the mesh.
     - ``DiscretePlaneWaveAxial``

The polarisation angle ``psi`` is in degrees. For propagation along +x,
``psi=0`` gives an electric field along −y and ``psi=90`` gives +z.
For a gated pulse, specify both ``start`` and ``stop`` in seconds.

Material and mesh requirements
==============================

In a uniform lossless medium the solver delays the waveform at each
surface point by the propagation time. The material on either side
of each injection face must agree. Keep the faces clear of the PML.
With native geometry Gmsh inserts all six rectangles. An imported mesh
must already contain the corresponding interior triangle faces.

The uniform lossless TF/SF source supports every time integrator
available on its region on CPU, CUDA and Metal. For axial illumination of
layered, lossy or dispersive media see :ref:`dgtd-terrain`. Normalised
radar cross section (RCS) requires a homogeneous, lossless, isotropic
background. For the scatterer, choose the :doc:`material <DGTD_materials>`
and :doc:`wall conditions <DGTD_boundaries>` independently.

.. _dgtd-plane-wave-2d:

Plane waves in two dimensions
=============================

Choose an in-plane propagation vector and a polarisation compatible
with the active fields. The TF/SF box becomes a closed contour. With
local time stepping, the two triangles sharing each injection edge use
the fine step. The solver tabulates the incident waveform on that clock.
For scattering width, use a second :ref:`observation contour <dgtd-ntff-2d>`.

.. _dgtd-subgrid-plane-wave:

Illuminating a DGTD subgrid
===========================

**Source on the Yee host.** Enclose the subgrid in the total-field region.
Keep the injection faces clear of the subgrid and its exterior layer.
On a 162 mm host with 3 mm cells and a DG box from 54 to 108 mm,
these commands place the injection faces at 30 and 132 mm.

.. code-block:: python

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   scene.add(g.PlaneWave(p1=(0.030,) * 3, p2=(0.132,) * 3,
                         axis="x", psi=90, waveform_id="pulse"))

Here the Yee host launches a discrete plane wave. A Yee monitor outside
the injection box samples the scattered field.

**Source inside the subgrid.** Add the waveform and source to the
``SubGridDGTD``. The entire injection box must fit inside the coupling
boundary. The scattered field then propagates out through the subgrid
and into the host. A native NTFF surface can fit between the injection
box and the coupling boundary.

Checking the illumination
=========================

A ``PlaneWaveStudy`` records the resolved polar angle and azimuth
in ``actual_angles`` for each case. Use the
:ref:`incident spectrum and validity mask <dgtd-rcs-validity>` to check
which frequencies have sufficient illumination.

Compare the :ref:`standalone sphere <dgtd-sphere>` and
:ref:`sphere on a Yee host <dgtd-sphere-coupled>` to see how the
source and monitor positions change.
