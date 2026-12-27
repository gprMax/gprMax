*******************************
Choose a DGTD subgrid interface
*******************************

Start with the box and material assignments in :doc:`DGTD_subgrid`.
A reflected pulse can come from the object, the coupling surface or the
outer boundary. Run an empty box first to isolate the interface signal.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-interface-matching:

Reducing reflection at the interface
=====================================

This section describes the six faces of a 3D box. For TM and TE in a
plane see :ref:`dgtd-2d-interface-matching`.

Even in vacuum, the same tangential electric field can produce different
magnetic responses on the two grids. This mismatch reflects part of the
incident wave. To reduce the return, gprMax adjusts electric and magnetic
masses in the Yee cells next to each face. Set ``interface_matching``
on ``SubGridDGTD`` to choose the correction. The separate
``DGTDMesh(match_yee=...)`` setting controls boundary triangulation.

.. list-table:: Available matching options
   :header-rows: 1
   :widths: 24 11 15 15 17 18

   * - ``interface_matching``
     - Exterior Yee rows
     - Impedance matching
     - Transverse correction
     - Edge and corner matching
     - Transmission phase correction
   * - ``"auto"``
     - 1–4
     - Automatic
     - Automatic
     - Automatic
     - —
   * - ``"auto-scan"``
     - 1–4
     - Common
     - Common
     - Common
     - —
   * - ``"none"``
     - 1
     - —
     - —
     - —
     - —
   * - ``"compact"``
     - 3
     - ✓
     - —
     - —
     - —
   * - ``"broadband"``
     - 4
     - ✓
     - ✓
     - ✓
     - —
   * - ``"broadband-phase"``
     - 4
     - ✓
     - ✓
     - ✓
     - ✓

In vacuum the default ``"auto"`` tries ``"broadband"`` first, then ``"compact"``,
then ``"none"``. It checks all six faces and uses one profile for the
whole box. A moving source can change the selection between shots on
a reused mesh. Use ``"auto-scan"`` to :ref:`choose a common profile across
shots <dgtd-scan>`. For a controlled comparison, request a profile explicitly.
The solver then reports an error if that profile cannot be used.

.. code-block:: python

   region = g.SubGridDGTD(
       p1=(0.036,) * 3, p2=(0.048,) * 3, interface_matching="broadband"
   )
   region.add(g.DGTDMesh(max_frequency=8e9, match_yee=False))
   region.add(g.DGTDSolver(field_order=2))

* Use ``"none"`` for the geometric Whitney reference. Even this option
  requires one eligible exterior layer.
* Use ``"compact"`` when only three rows are available. It adjusts the
  diagonal masses and keeps the original Whitney trace.
* Use ``"broadband"`` for general scattering. It also corrects the
  tangential fields passed to Whitney interpolation and the magnetic
  return, with separate weights for face interiors, edges and corners.
  One fixed set of coefficients covers the pulse. The calibration
  targets 6–10 Yee cells per wavelength. Reflection can still increase
  near a deep angular minimum.
* Use ``"broadband-phase"`` to reduce the phase advance through a finite
  box for near-axial waves. It applies an additional delay to the mean
  and two slopes of each tangential field across a face patch. This
  couples samples within a patch in one host step. For oblique incidence
  or backscatter, compare with ``"broadband"`` on the same mesh. The
  phase correction can increase the error and is never automatic.

The matching network works with both Verlet methods. Under LTS-Verlet,
the shared electric edges and adjoining magnetic samples still exchange
fields at every fine step. The remaining exterior rows keep the host
step. A slower tetrahedron inside the box does not change the matching
profile. The two automatic choices are independent. ``time_integrator``
selects the DG stepping method and ``interface_matching`` selects the
profile allowed by the Yee host.

Matching requires a cubic, nondispersive Yee host at the full 3-D
Courant step. For a reduced host step, ``"auto"`` selects ``"none"``.
For the explicit matched profiles, leave the indicated number
of homogeneous, lossless, isotropic cells with :math:`\epsilon_r=\mu_r=1`
between every box face and the boundary or PML.
A material with these properties can have any name. A dielectric target
can sit inside the DG box. Keep Yee sources, ports, TF/SF and NTFF
surfaces, impedance surfaces, SAR samples and Yee subgrids clear of
the matched layers. The solver checks the surrounding solid cells,
staggered material IDs and the samples read by the outermost curls.

For electric conductivity, ``"auto"`` looks up a spatial calibration in
``gprMax/dgtd/material_matching.py``. The keys are relative permittivity,
conductivity times cell width in siemens, and the cube width in cells.
The experimental entries apply to P2 cubes four or six cells wide with
:math:`\mu_r=1`, zero magnetic conductivity and the same medium touching
the interface on both sides. For example, 0.01 S/m at 3 mm has the same
key as 0.015 S/m at 2 mm. The selection tries an eligible four-row fit,
then an eligible three-row fit, subject to the same clearance checks.
Missing entries, failed calibration comparisons and insufficient clearance
give geometric Whitney coupling. There is no interpolation or runtime
optimisation. The one-cell exterior must still be valid. The calibration
uses homogeneous inserts. Accuracy with other meshes, targets and sources
can differ from the measured results.

The CPU, CUDA and Metal bulk updates use a private copy of the material index
array. Physical material IDs remain unchanged. The modified masses enter
the usual exchange bound, so the exchange coefficient and fine step count
can change. Interference between faces and the target can still increase the error of a finite
scattering calculation. Place field probes beyond all matched rows when
comparing with an unmodified Yee field. Within those rows the conserved
magnetic flux uses the local mass weights.

In the HDF5 output, ``/dgtd`` records the requested option in
``interface_matching_requested``, the actual profile in ``interface_matching``
and the selection reason in ``interface_matching_reason``. The attributes
``interface_matching_version``, ``interface_matching_rows`` and
``phase_correction`` identify the calibration, exterior width and phase
model (``"none"`` or ``"aperture"``). The one-cell reference has no
``yee_storage`` group.

For a matched interface, ``/dgtd/yee_storage`` contains the four-column
``rows`` array and the component-major indices, masses and exterior
fractions for each field (``E_ids``, ``E_mass``, ``E_fraction`` and their
``H`` counterparts). Both broadband options use
``yee_trace="transverse-whitney"`` and also record ``perimeter_rows``,
``edge_rows``, ``aperture``, ``transverse`` and ``edge_transverse``.
Conductive profiles are reported as ``"material-3"`` or ``"material-4"``.
They use the same trace type and record ``aperture`` and ``transverse``.
These names are output labels. Select them through ``"auto"``.

For ``"broadband-phase"``, the diagonal masses give the base term.
Each line in ``E_lines`` has a zero-based patch index in ``E_groups``
and three coefficients in ``E_projection``. The patch blocks are in
``E_additions``. The H arrays follow the same convention. The difference
weights are in ``phase_weights`` and the slope factors in ``aperture_slopes``.
See :ref:`dgtd-interface-matching-theory` for their definitions.

Choosing a profile for a finite box
-----------------------------------

The archived empty subgrid test used uniform Verlet. It compares
the complex electric field with a
uniform Yee run at seven frequencies spanning 6–10 cells per wavelength.
Two upstream planes measure the relative field difference. It includes
returns from the far face, edges and corners. Two downstream planes
measure the transmission phase relative to the Yee field.

.. figure:: ../../testing/dgtd/subgrid_interface_matching/figures/comparison.png
   :alt: Upstream field residuals and transmission phase errors at normal and 45 degree incidence for each matching profile.

   The vacuum insert spans 8 by 10 by 10 Yee cells and contains 4,800
   P2 tetrahedra. The automatic setting selected broadband matching
   at both angles.

At normal incidence, ``"broadband"`` reduced the RMS upstream residual
from 11.340% with Whitney coupling to 3.160%. Adding the phase correction
reduced the RMS transmission phase error from 3.774° to 0.235° and
raised the upstream residual slightly to 3.261%. At 45°,
``"compact"`` gave the lowest upstream residual (0.730%) and
``"broadband"`` gave the smallest phase error (0.079°).

.. code-block:: console

   python -m testing.dgtd.subgrid_interface_matching.compare --gpu 0 --output runs/subgrid_interface_matching/comparison
   python -m testing.dgtd.subgrid_interface_matching.plot --runs runs/subgrid_interface_matching/comparison --output runs/subgrid_interface_matching/comparison

Driving the dispersive sphere from a terminal
=============================================

To drive the anisotropic Debye sphere from its centre, remove the
``Waveform`` and ``HertzianDipole`` on the main scene. Add this voltage
source after the sphere declaration and keep both receivers.

.. code-block:: python

   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   region.add(g.VoltageSource(p1=(0.042,) * 3, polarisation="z",
                              resistance=500, waveform_id="pulse", id="feed"))

See :ref:`dgtd-voltage-feed` for the voltage and current conventions.
The 500 Ω source uses the tetrahedron containing its centre as the gap.
For a physical feed with a fixed extent, use ``gap`` to name a meshed
volume. Read the terminal voltage from ``/dgtd/ports/feed/Vtotal``.

The solver updates the current, conductivity and polarization together
at the electric midpoint. Set ``resistance=0`` to impose the waveform
at each active fine-step endpoint. Voltage and current are recorded at
the same host times, including the final sample. Both subgrid methods
default to P2 and a DG Courant factor of 0.75.
