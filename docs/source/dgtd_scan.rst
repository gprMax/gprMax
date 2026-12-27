.. _dgtd-scan:

Previewing the matching profile for a scan
==========================================

Moving a transmitter closer to a DGTD box can leave too few unaffected
Yee rows for a fitted interface. The default ``interface_matching="auto"``
chooses a profile independently for each shot. To check the entire
trajectory before solving, use ``geometry_fixed=True`` and
``geometry_only=True`` with two or more shots.

.. code-block:: python

   import json
   from math import inf
   from pathlib import Path

   import gprMax as g

   def scene(matching="auto"):
       model = g.Scene()
       model.add(g.DomainMode(mode="TM"))
       model.add(g.Domain(p1=(0.12, 0.12, inf)))
       model.add(g.Discretisation(p1=(0.005,) * 3))
       model.add(g.PMLThickness(thickness=3))
       model.add(g.TimeWindow(iterations=64))
       model.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
       model.add(g.HertzianDipole(p1=(0.025, 0.035, inf), polarisation="z",
                                 waveform_id="pulse"))
       model.add(g.SrcSteps(p1=(0.005, 0, 0)))
       model.add(g.Rx(p1=(0.09, 0.06, inf), outputs=["Ez"]))

       patch = g.SubGridDGTD(p1=(0.05, 0.05, 0), p2=(0.07, 0.07, inf),
                             interface_matching=matching)
       patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
       patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
       model.add(patch)
       return model

   g.run(scenes=[scene()], outputfile="survey", n=3,
         geometry_fixed=True, geometry_only=True)
   report = json.loads(Path("survey.dgtd.scan.json").read_text())
   for shot in report["shots"]:
       print(shot["shot"], shot["nearest_source"], shot["clear_rows"], shot["profile"])

The example moves a source one cell towards a vacuum patch between shots.
For the TE and 3D variants, see
``examples/dgtd_subgrid/scan/dgtd_scan.py``.

.. list-table:: Expected profile choices
   :header-rows: 1

   * - Shot
     - Clear rows
     - ``"auto"``
     - ``"auto-scan"``
   * - 1
     - 4
     - ``broadband``
     - ``none``
   * - 2
     - 3
     - ``compact``
     - ``none``
   * - 3
     - 2
     - ``none``
     - ``none``

Holding the profile fixed
-------------------------

Choose ``interface_matching="auto-scan"`` when comparing shots that should
share one coupling stencil. The solver takes the widest eligible
automatic profile that fits every requested position. In the example
only the one-row geometric profile fits shot 3. Requesting only the
first two shots would allow the three-row compact profile for both.

.. code-block:: python

   g.run(scenes=[scene(matching="auto-scan")], outputfile="common",
         n=3, geometry_fixed=True)

The selection uses the host material, time step, polynomial order and
clearance checks for the relevant :ref:`3D <dgtd-interface-matching>` or
:ref:`2D <dgtd-2d-interface-matching>` solver. It also works for a
:ref:`layered interface <dgtd-layers>`. Each live position is checked
again before the mesh is reused. With ``"auto-scan"``, an intersection
with the mandatory one-cell exterior fails before any shot is solved.
Explicit profiles remain strict and never fall back. A multi-shot
common selection requires fixed geometry.

Reading the forecast and output
-------------------------------

The geometry preview writes one ``.dgtd.scan.json`` file alongside the
numbered mesh outputs. The forecast covers the requested shot range,
including a restart specified by ``i``. Shot numbers start at one.

* ``clear_rows`` counts the largest number of exterior rows that leave
  the nearest host source or terminal outside the expanded box. A
  source on the outer edge of a stencil conflicts with it. For a
  source offset along several axes, the largest axial separation from
  the box determines the clearance. The source index is in Yee cells.
* ``nearest_source`` identifies one limiting source. Both fields are
  ``null`` when the scene has no host point source or terminal. Only
  host electric and magnetic dipoles follow ``SrcSteps``. Absolute
  ``GPRStudy`` positions take precedence. Receivers and native DG
  drives do not occupy the Yee matching rows.
* ``profile`` and ``rows`` describe the profile that fits this shot under
  the requested policy before enforcing a common choice. ``reason``
  records material or time-step restrictions and obstacles encountered
  when trying wider stencils, including PMLs and fixed surfaces.
  ``selected_profile`` includes any common selection. A missing valid
  profile appears as ``null``.
* ``clearance_changes`` and ``profile_changes`` list shots that differ
  from their predecessor. ``limiting_shot`` identifies the first shot
  with minimum source clearance. ``common_profile`` is the widest
  eligible choice shared by all shots.

In each HDF5 file, inspect ``/dgtd`` attributes
``interface_matching_requested``, ``interface_matching`` and
``interface_matching_reason`` for the request, actual profile and
selection reason. Multi-shot ``"auto-scan"`` solves also record
``interface_matching_per_shot`` and ``interface_matching_limiting_shot``.
When a host source or terminal is present,
``interface_matching_nearest_source`` and ``interface_matching_clear_rows``
describe its position on that shot.
