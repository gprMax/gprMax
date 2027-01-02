**************************
DGTD antenna examples
**************************

Feed and radiation measurements
===============================

.. _dgtd-line-validation:

Dipole impedance with line and cylindrical feeds
------------------------------------------------

How much does the feed model change the input impedance of a 50 mm
dipole? Two 23 mm PEC rods with :math:`4\,\mathrm{mm}\times 4\,\mathrm{mm}`
square cross sections face each other across a 4 mm vacuum gap.
DGTD uses either a :ref:`regularized line <dgtd-line-theory>` or a
fitted cylinder. Yee FDTD represents the cylinder on a Cartesian
grid. COMSOL RF uses a fitted cylinder. These four models use a
physical feed radius of 0.5 mm. CST uses a line port defined by
two points at the centres of the opposing rod faces.

A 2.5 GHz Ricker pulse drives a 50 Ω port in both DGTD runs. Each uses
P2 fields and four levels of local time stepping over 3.5 ns. FDTD
uses the same pulse and analysis window. COMSOL solves the frequency-domain
problem at nine frequencies between 2 and 3 GHz. CST selects its
frequencies automatically over the same band. All five spectra
refer to the full antenna at 50 Ω.

.. figure:: ../../examples/dgtd/dipole/dipole.png
   :alt: Input resistance, reactance and reflection from 2 to 3 GHz for five dipole models.
   :align: center

   Markers show the nine frequencies common to DGTD, FDTD and
   COMSOL and the six direct solutions in the
   :download:`CST sweep <../../examples/dgtd/dipole/results/cst.csv>`.

**Why the line port matters.** The magnetic field around an ideal line
current grows as :math:`1/r` near the axis. If the mesh sets the effective
radius, refinement can change the inductance and hence the input
reactance. DGTD uses :ref:`singularity subtraction <dgtd-line-theory>`
for this feed. It projects a smooth current onto the mesh. A local
circuit then corrects for the difference in self-impedance between
the 0.5 mm feed and the smooth current distribution.

At 2.5 GHz, both DGTD feeds give 3.54 Ω of reactance. The FDTD and
COMSOL cylinders give 1.81 Ω and 1.30 Ω, respectively. The CST
two-point line port gives :math:`55.02+j52.00\,\Omega`. For this port,
the tetrahedral solver reports that the specified radius has no effect.
The :ref:`mesh history <dgtd-dipole-cst-mesh>` shows how the reactance
changed with refinement at 3 GHz.

The table below compares the three time-domain runs with COMSOL at
the nine frequencies they share.

.. list-table:: Time-domain results relative to the refined COMSOL cylinder
   :header-rows: 1
   :widths: 32 24 22 22

   * - Solver and feed
     - :math:`Z_\mathrm{in}` at 2.5 GHz (Ω)
     - Max. relative difference in :math:`Z_\mathrm{in}`
     - Max. :math:`|\Delta S_{11}|`
   * - DGTD, :download:`regularized line <../../examples/dgtd/dipole/results/line.csv>`
     - 61.827 + j3.539
     - 4.57%
     - 0.02289
   * - DGTD, :download:`fitted cylinder <../../examples/dgtd/dipole/results/volume.csv>`
     - 61.673 + j3.539
     - 4.73%
     - 0.02396
   * - Yee FDTD, :download:`voxelized cylinder <../../examples/dgtd/dipole/results/fdtd.csv>`
     - 61.417 + j1.806
     - 5.60%
     - 0.03152
   * - COMSOL, :download:`fitted cylinder <../../examples/dgtd/dipole/results/comsol_1.csv>`
     - 63.693 + j1.303
     - Reference
     - Reference

The two DGTD curves nearly coincide. Their largest relative
impedance differences from COMSOL occur at 2.5 GHz. The FDTD
difference peaks at 2.25 GHz. The :ref:`Yee mesh study <dgtd-dipole-yee>` shows how grid spacing
affects the reactance.

From a source checkout, run :download:`plot.py <../../examples/dgtd/dipole/plot.py>`
with NumPy and Matplotlib to reproduce the figure from the saved spectra.

.. code-block:: console

   python -m examples.dgtd.dipole.plot --output dipole.png

Run the models
^^^^^^^^^^^^^^

Run :download:`run.py <../../examples/dgtd/dipole/run.py>` once per
DGTD feed. Start at level 0 to check the setup. The commands below
use level 2 to reproduce the figure. Append ``--gpu 0`` to the DGTD
commands to use CUDA. The default is CPU.
The :download:`FDTD script <../../examples/dgtd/dipole/run_fdtd.py>`
accepts the same GPU option. Use ``--cells-per-mm 2`` for a smaller
first run.

.. code-block:: console

   python -m examples.dgtd.dipole.run line2 --feed line --level 2
   python -m examples.dgtd.dipole.run volume2 --feed volume --level 2
   python -m examples.dgtd.dipole.run_fdtd fdtd --cells-per-mm 6

The :download:`COMSOL script <../../examples/dgtd/dipole/run_comsol.py>`
requires MPh and a licensed COMSOL 6.4 RF Module installation.
Omit the first command and the ``--comsol`` option to use the saved
COMSOL sweep.

.. code-block:: console

   python -m examples.dgtd.dipole.run_comsol refined.csv --level 1
   python -m examples.dgtd.dipole.plot --line line2.csv --volume volume2.csv --fdtd fdtd.csv --comsol refined.csv

The :download:`CST script <../../examples/dgtd/dipole/run_cst.py>`
requires a CST solver license and the CST Python libraries. Run it in
a new output directory. The discrete port spans the gap from
:math:`z=-2` mm to :math:`z=2` mm. The native frequency-domain solver
refines the tetrahedral mesh and selects the frequency samples.
CST Studio Suite 2025 used seven mesh passes at 3 GHz and returned
1,001 points on the broadband curve. The ``solved`` column identifies
the six direct samples.

.. code-block:: console

   python -m examples.dgtd.dipole.run_cst cst_run
   python -m examples.dgtd.dipole.plot --cst cst_run/cst.csv

**The DGTD port.** A PEC symmetry plane through the gap at
:math:`z=0` reduces the problem to the positive half. Current is the
same in both halves. Each half has half the voltage and sees 25 Ω.
The incident Ricker pulse on the half model has amplitude 0.25 V and
centre frequency 2.5 GHz. This gives a 1 V open-circuit drive for the
full dipole.

.. literalinclude:: ../../examples/dgtd/dipole/run.py
   :language: python
   :start-at: domain.add(g.Waveform
   :end-at: domain.add(g.TransmissionLine
   :dedent: 4

For ``line`` the two points run from the symmetry plane to the PEC
contact. The regularisation radius is explicit so the band cannot
change the physical feed. The support radius is 1.8 mm. For ``volume``
the Gmsh model cuts a cylinder out of the air and labels it ``feed``.
The cylinder contains the same vacuum as its surroundings. Quadratic
geometry follows its circular rim. The terminal measures the field
over that physical group.

**Read the impedance.** Transform the terminal voltage and current
at the same frequencies and times. The stored voltage is for one
half of the antenna. Use the following relations for the full dipole.

.. math::

   Z_{\rm in}(f)=2\frac{\widehat V_{\rm total}(f)}
                           {\widehat I_{\rm total}(f)},\qquad
   S_{11}(f)=\frac{Z_{\rm in}(f)-50\,\Omega}{Z_{\rm in}(f)+50\,\Omega}.

The script checks the source equation on every sample and evaluates
the DFT at 25 MHz intervals from 1 to 5 GHz, subject to the saved mesh
frequency limit. Both DGTD runs use LTS-AB3 with a Courant factor of
0.25, 30 mm of air from the rod to the absorber and a 12 mm PML.

**The COMSOL feed.** Quadratic Nédélec
`curl elements <https://doc.comsol.com/6.4/doc/com.comsol.help.woptics/woptics_ug_optics.6.89.html>`_
represent the electric field. A uniform axial current density of 1 A
divided by the full disk area fills the cylindrical vacuum gap.
Magnetic symmetry at :math:`x=0,y=0` and electric symmetry at
:math:`z=0` leave one octant to solve. Divide the full voltage
:math:`-4\,\mathrm{mm}\,\langle E_z\rangle_{\mathrm{feed}}` by the
current through the full meshed cross section to obtain the impedance.

Mesh sensitivity
^^^^^^^^^^^^^^^^

**DGTD.** Repeat both DGTD runs at levels 0 and 1, giving each output
a new name. The maximum size falls from 6 to 4.75 to
3.75 mm. Local targets around the line support are 0.94, 0.70 and
0.52 mm. The cylinder uses 0.43, 0.33 and 0.25 mm at the feed to
resolve the smaller physical disk. The radius and terminal endpoints
stay fixed.

.. list-table:: Full dipole input impedance at 2.5 GHz
   :header-rows: 1
   :widths: 12 22 22 22 22

   * - Level
     - Line elements
     - Line (Ω)
     - Volume elements
     - Volume (Ω)
   * - 0
     - 14,081
     - 65.239 + j4.450
     - 14,350
     - 62.393 + j4.658
   * - 1
     - 26,415
     - 62.519 + j3.924
     - 27,021
     - 62.035 + j3.982
   * - 2
     - 52,054
     - 61.827 + j3.539
     - 52,669
     - 61.673 + j3.539

Across the 41 samples from 2 to 3 GHz, the largest relative impedance
difference between the two DGTD models fell from 5.72% on level 0 to
0.34% on level 2, using the volume feed as the denominator.
The last refinement changed the line impedance by at most 1.45%
and the volume impedance by 1.17%, each relative to its finer
result. The largest absolute difference in complex :math:`S_{11}`
between the two finest feeds was 0.00193. Extending the DFT
window from 3 to 3.5 ns changed complex :math:`S_{11}` by less than
0.00018 on all six DGTD meshes.
These checks describe this antenna and band. They do not establish
an accuracy bound for other contacts. When the gap is known, a fitted
volume also resolves the local fields that the compact port smooths.

**COMSOL.** Run ``python -m examples.dgtd.dipole.run_comsol base.csv --level 0``
for the :download:`base mesh <../../examples/dgtd/dipole/results/comsol_0.csv>`.
It has 9,848 tetrahedra in the octant, including 387 in the feed.
Reducing the air, arm and feed targets from 11, 1 and 0.24 mm to
7, 0.5 and 0.12 mm gives 36,308 tetrahedra, including 3,380 in the feed.
The largest changes are 0.92% in complex impedance relative to the
refined solution and 0.00551 in complex :math:`S_{11}`. The mesh check
does not bound the absolute error. The open boundaries also differ.
COMSOL uses a second-order scattering boundary at a radius of 90 mm,
whereas DGTD uses a rectangular PML.

.. _dgtd-dipole-cst-mesh:

**CST.** The solver adapted the mesh at 3 GHz. Over
:download:`seven passes <../../examples/dgtd/dipole/results/cst_mesh.csv>`,
the mesh grew from 527 to 4,206 tetrahedra and the reactance rose from
63.75 to 114.80 Ω. On the last pass, :math:`|\Delta S_{11}|=0.0194`
met the solver's stopping criterion. Resistance changed by only 0.09 Ω,
while reactance rose by 7.49 Ω, from 107.31 to 114.80 Ω. At 2.5 GHz
the solver used only the final mesh. These data cannot establish
convergence at 2.5 GHz or identify how CST treats the line singularity.

.. _dgtd-dipole-yee:

Mesh sensitivity of a voxelized cylinder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Yee model uses the native FDTD ``TransmissionLine``
with a tagged cylindrical gap and the same rods, vacuum gap, nominal
radius and 50 Ω full-antenna reference. Each run has 16 mm of air and
a 6 mm PML. The DFT uses the first 3.5 ns of a 4 ns record. For Yee
the electric voltage samples on either side of a half-step are averaged
to match the terminal current time. The PEC symmetry plane and voltage
scaling are the same as in the DGTD example.

.. list-table:: Native Yee volume port at 2.5 GHz
   :header-rows: 1
   :widths: 25 25 25 25

   * - Grid step (mm)
     - Cells
     - Resistance (Ω)
     - Reactance (Ω)
   * - 0.5
     - 866,304
     - 61.820
     - 0.086
   * - 0.25
     - 6,930,432
     - 61.507
     - 2.479
   * - 0.2
     - 13,536,000
     - 61.454
     - 3.551
   * - 1/6
     - 23,390,208
     - 61.417
     - 1.806

The grid represents the circle with whole voxels. Refining changes
which edges carry current. The resistance settled much faster than
the reactance. The last change in complex impedance reached 3.17%
over 2–3 GHz, so the finest Yee curve remains mesh sensitive. The
close reactance agreement on the 0.2 mm grid alone would overstate
the accuracy of this comparison.

The :download:`mesh study <../../examples/dgtd/dipole/results/refinement.csv>`
lists complex impedance and reflection at all 41 comparison frequencies.
Use :download:`the validation driver <../../testing/validation/dipole_feeds.py>`
from a source checkout to repeat the six DGTD and four Yee simulations.
The example README explains how to run these one at a time.

.. _dgtd-antenna:

A coax-fed monopole with a radiation pattern
--------------------------------------------

The example models a coaxial feed passing through a metal ground disk.
Its centre conductor extends 12 mm above the disk to form the monopole.
The two outputs are the reflection at the feed from 3 to 6 GHz and the
radiation pattern at 3, 4.5 and 6 GHz. Run the baseline first, then
:ref:`refine the mesh <dgtd-monopole-refinement>` and check how much
the reflection changes.

The ``gprMax[dgtd]`` extra installs Gmsh for
DGTD meshing on x86-64 Linux and Windows and on Intel and Apple Silicon
Macs. Run the baseline on the CPU from the directory containing
``examples/``.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole

You can also
:download:`download monopole.py <../../examples/dgtd/coaxial_monopole/monopole.py>`
and run ``python monopole.py`` in its directory. Either command writes
``monopole.h5`` to the working directory. To see the mesh before running
the time steps, use the :ref:`mesh preview <dgtd-monopole-preview>`.

Read the script from ``make_scene()``. It sets the recording time and the
outer box. ``add_monopole(domain)`` puts the conductors, source, measuring
surface and mesh settings into that box. Finally, ``g.run`` builds the
mesh and advances the fields. Within ``add_monopole``, ``region`` is the
domain passed in. All gprMax coordinates are in metres. The helper
``point(x, y, z)`` accepts drawing coordinates in millimetres measured
from the centre of the ground disk and translates them into global metres.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :start-at: import numpy

To inspect this run, go to :ref:`dgtd-read-monopole`. To build your own
model, first define the materials. Draw each solid or sheet and assign
its material by ID. Add the feed, the absorbing layers and the surfaces
where you want to record fields. With those features in place,
``DGTDMesh`` sets the element sizes and ``g.run`` calls Gmsh to mesh the
geometry before the time integration begins. The earlier sections on
materials and meshing use this model for their code fragments.

.. _dgtd-monopole-preview:

Check the coaxial mesh
^^^^^^^^^^^^^^^^^^^^^^

Save a :ref:`geometry preview <dgtd-first-mesh>` for Gmsh and ParaView
without advancing any fields.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole --geometry-only --output monopole_preview

Open ``monopole_preview.dgtd.vtkhdf`` in ParaView and click **Apply**.
Choose **Surface With Edges** and use **Slice** through the feed axis.
Alternatively, open ``monopole_preview.dgtd.msh`` in Gmsh.
Look for a continuous ring of vacuum elements around the pin at
the port and an opening into the air above the disk, as in the monopole
mesh figure. A closed opening or a missing ring indicates a geometry or
material assignment to fix before solving.

.. figure:: ../../images_shared/dgtd_coax_monopole_mesh.png
   :alt: Axial sections of the straight coax mesh and the finite-ground monopole mesh. Orange segments mark the reference planes.

   Sections through the physical meshes. Orange lines mark the port
   reference planes. The matched guides beyond those planes are omitted.
   In the left panel the annulus carries the wave between the two ports.
   In the right panel the annulus opens at the ground disk and the mesh
   continues into the radiation region. The white conductors contain
   no field elements.

.. _dgtd-monopole-refinement:

Refining the monopole mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep ``monopole.h5`` as a reference. Build a fresh copy of the scene
and add ``DGTDMeshRefinement`` before calling ``g.run``. This keeps the
same feed, coarse mesh preset, P2 fields and 1.2 ns recording window.
Run both snippets in the directory containing ``monopole.h5``.
If you downloaded only the example file, use
``from monopole import make_scene`` instead.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   scene = make_scene()
   # One pilot marks the top 1% and limits estimated work to twice the baseline.
   scene.add(g.DGTDMeshRefinement(
       fraction=0.01, max_passes=1, max_work_ratio=2.0,
   ))
   g.run(scenes=[scene], outputfile="monopole_refined")

These are the defaults for one pass. A short P1 simulation ranks the
tetrahedra by the RMS divergence of the magnetic field, excluding the PML
and the auxiliary matched guide from the ranking. The top 1% guide local
sizing in Gmsh. With ``max_work_ratio=2.0``, the solver rejects a mesh
that more than doubles the element count, the number of fine steps per
second of simulated time or the estimated work. The final simulation
starts with zero fields. A geometry-only preview skips the pilot.

To run on the first CUDA device, add ``gpu=[0]`` to ``g.run`` in both
the baseline and refined runs.

Check the decision and compare the reflection at 6 GHz on both meshes.
The port stores additional frequencies for mode tracking, so select the
frequency by value and check the validity flags.

.. code-block:: python

   import h5py
   import numpy as np

   for name in ("monopole", "monopole_refined"):
       with h5py.File(name + ".h5", "r") as out:
           mesh = out["dgtd"]
           if "mesh_refinement" in mesh:
               trial = mesh["mesh_refinement/pass_1"]
               print("Pass 1", trial.attrs["reason"])
               if trial.attrs["accepted"]:
                   print("Marked", len(trial["marked_centers"]), "of", trial.attrs["eligible"])
                   print("Local target in metres", trial["targets"][0, 3])
           port = out["eigenmode_ports/port1"]
           i = np.flatnonzero(np.isclose(port["frequency"][:], 6e9)).item()
           if not (port["power_wave_valid_S"][0, i]
                   and port["coefficient_valid_S"][0, i]):
               raise ValueError(f"Invalid reflection at 6 GHz in {name}")
           s11_db = 20 * np.log10(abs(port["S"][0, i]))
           print(name, mesh.attrs["physical_tetrahedra"], out.attrs["Iterations"],
                 f"{s11_db:.3f} dB")

On an NVIDIA TITAN RTX with Gmsh 4.15.2, the pilot marked 28 of
2,800 eligible tetrahedra and set a 2 mm local size on nearby conductor
surfaces. The solver accepted this mesh. Both runs used 12,240 additional
tetrahedra in the matched guide.

.. list-table:: Matched monopole over 1.2 ns
   :header-rows: 1

   * - Mesh
     - Physical tetrahedra
     - Output samples
     - Stepping time
     - :math:`S_{11}` at 6 GHz
   * - Baseline
     - 22,118
     - 15,779
     - 304.08 s
     - −8.146 dB
   * - One pass
     - 22,076
     - 16,793
     - 294.94 s
     - −8.150 dB

Local refinement changed the mesh around the conductors. Remeshing the
whole domain gave 42 fewer physical tetrahedra, yet the smaller stable
step required 6.4% more samples. The pilot and remeshing took another
21.30 s. These timings are single runs on a shared machine.

Across the :download:`seven samples at the native port impedance <../../examples/dgtd/coaxial_monopole/results/monopole_refinement.csv>`
from 3 to 6 GHz, the largest change in reflection magnitude was
0.0041 dB at 6 GHz. This measures sensitivity to one refinement pass.
Check the radiation pattern separately if it determines your design.

To reproduce the mesh sections and CSV from a source checkout, keep
the two monopole outputs in the repository root. Run the
:ref:`through-line control <dgtd-coax-reference>` and then the
:download:`plotting script <../plots/coaxial_monopole.py>`.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.run_dgtd --through
   python -m docs.plots.coaxial_monopole

Increase ``fraction`` to mark more of the pilot mesh or set ``target_size``
in metres to control the local size. Increase ``max_passes`` to repeat
the procedure. If a candidate exceeds ``max_work_ratio``, the solver
keeps the last accepted mesh. The ratio limits estimated work, so time
the complete run including the pilot when comparing costs. See
:ref:`dgtd-mesh-refinement` for the indicators and per-pass diagnostics.

.. _dgtd-monopole-gpu:

Run the monopole on CUDA or Metal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following call runs the :ref:`monopole <dgtd-antenna>` on CUDA
with its default P2 solver. Use the CUDA installation described in :doc:`accelerators`.
On CPU, omit ``gpu=[0]``. To try
P3 on the same quadratic geometry, set ``geometry_order=2`` in the
existing ``DGTDMesh`` declaration and add
``domain.add(g.DGTDSolver(field_order=3))`` inside ``make_scene`` before
returning the scene.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda", gpu=[0])

On Apple Silicon, install the :ref:`Metal extra <dgtd-domain-metal>`.
Use ``metal=True`` for a single-precision run.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_metal", metal=True)

.. _dgtd-results:

Antenna reflection and radiation patterns
-----------------------------------------

Start with the :ref:`monopole <dgtd-antenna>`. To inspect the archived
data before running a full model, use ``python -m examples.dgtd.coaxial_monopole.plot``
from the directory containing ``examples/``. The first calculation below
uses your own HDF5 output.

.. _dgtd-read-monopole:

Inspect the monopole output
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
Check both ``power_wave_valid_S`` and ``coefficient_valid_S``. For radiation, read
the two polarisation components, combine their magnitudes and scale each
angular cut to its own peak.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("monopole.h5") as out:
       mesh = out["dgtd"]
       print(mesh.attrs["order"], mesh.attrs["geometry_order"], mesh.attrs["time_integrator"])
       print(mesh.attrs["tetrahedra"], mesh.attrs["curved_tetrahedra"], mesh.attrs["mesh_sha256"])
       port = out["eigenmode_ports/port1"]
       freq = port["frequency"][:]
       keep = (freq >= 3e9) & (freq <= 6e9)
       keep &= port["power_wave_valid_S"][0, :].astype(bool)
       keep &= port["coefficient_valid_S"][0, :].astype(bool)
       keep &= np.isfinite(port["S"][0, :])
       s11 = port["S"][0, :][keep]
       print(np.column_stack((freq[keep] / 1e9, 20 * np.log10(abs(s11)))))
       transform = out["ntff/box/frequency/ff"]
       cut_freq = transform["frequencies"][:]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

The supplied example requests seven reflection samples and a ``pattern``
array of shape ``(3, 37)``. A CUDA run of this example with automatic
mode tracking used 22,118 physical tetrahedra and 12,240 in the matched
guide. It recorded 15,779 samples over 1.2 ns. All seven requested
frequencies passed both validity checks, with :math:`S_{11}` of −8.146 dB
at 6 GHz. The exact mesh and time step may vary with the Gmsh version.

The separate :download:`monopole benchmark <../../examples/dgtd/coaxial_monopole/run_dgtd.py>`
uses a matched coaxial feed and :ref:`mesh refinement <dgtd-monopole-refinement>`.
The accepted mesh has 22,076 physical tetrahedra and 12,240 in the matched
guide. The run recorded 16,793 samples. The near-to-far-field transform
used the upwind flux across 924 interior faces. At 6 GHz the reflection
is −8.15 dB at the numerical port impedance and −8.16 dB at 50 Ω.
The latter corresponds to 15.3% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.
Mode tracking can add samples outside the measurement band. For example,
the 18 GHz sample in this benchmark fails the power check. All seven
requested frequencies from 3 to 6 GHz pass both masks.

To view the pattern from the arrays above, plot one curve per frequency.
Zero dB marks the strongest direction of each cut. This plot compares
pattern shape. Absolute gain requires a power normalisation.

.. code-block:: python

   import matplotlib.pyplot as plt

   for f, amplitude in zip(cut_freq, pattern):
       plt.plot(theta, 20 * np.log10(np.maximum(amplitude, 1e-6)), label=f"{f/1e9:g} GHz")
   plt.xlabel("Polar angle from +z (degrees)")
   plt.ylabel("Normalized field magnitude (dB)")
   plt.ylim(-40, 1)
   plt.legend()
   plt.show()

The printed reflection uses the numerical port impedance. The archived
comparison below uses a common 50 Ω reference for all three solvers. COMSOL uses
quadratic Nédélec fields and cubic geometry. A boundary mode analysis
at 6 GHz supplies the fundamental TEM mode of the coax to its Numeric
waveguide port. The gprMax solvers compute their own port modes.
gprMax FDTD maps the same conductor dimensions to a 0.5 mm Yee grid.
The FDTD comparison drivers for the monopole, patch and horn retain
:ref:`the legacy guide declaration <legacy-virtual-waveguide>` to reproduce
the archived reference models. For a new model, use ``matched=True``
on ``EigenmodePort``.
The Yee driver uses 1–18 GHz for automatic tracking. A mode ambiguity
below 1 GHz can then be trimmed from the lower spectral guard while
retaining broadband coverage of every comparison frequency.
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.55 dB for FDTD and 0.065 dB for
DGTD. Each radiation cut is normalised to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.59%, 27.14% and 9.31% for FDTD and 0.173%, 0.257% and 0.176% for DGTD.
The :download:`mesh comparison <../../examples/dgtd/coaxial_monopole/results/summary.json>`
records three adaptive refinements at 6 GHz and checks at all three
radiation frequencies.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Magnitude and unwrapped phase of monopole S11 from 3 to 6 GHz.

   Monopole :math:`S_{11}` at the 50 Ω feed plane. The seven frequencies
   are identical for COMSOL, gprMax FDTD and gprMax DGTD.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole.png
   :alt: Normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Normalised electric-field magnitude in the :math:`\phi=0^\circ`
   plane at 3, 4.5 and 6 GHz.

Inspect the :download:`complex reflection samples <../../examples/dgtd/coaxial_monopole/results/monopole_s11.csv>`,
:download:`angular samples <../../examples/dgtd/coaxial_monopole/results/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../examples/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv>`.

.. _dgtd-microstrip:

A microstrip patch antenna on a finite substrate
------------------------------------------------

The :download:`microstrip model <../../examples/dgtd/microstrip_patch/run_dgtd.py>`
adds a lossy dielectric substrate between a finite PEC ground plane and a
rectangular PEC radiator. A coaxial probe connects to the radiator through
the substrate. COMSOL and gprMax DGTD build the antenna from the same
:download:`solid dimensions <../../examples/dgtd/microstrip_patch/geometry.json>`.
gprMax FDTD maps those dimensions to a 0.5 mm Yee grid. The feed
cross-sections show how the three solvers represent the circular bore.
All three solvers excite the fundamental coaxial mode. COMSOL uses
a Numeric waveguide port with a boundary mode analysis at 3.7 GHz.
We convert the reflected wave ratios to a common 50 Ω reference.
The pilot refined the P2/Q2 model from 42,104 to 46,877 tetrahedra,
including 5,922 curved elements. The LTS-AB3 solve used four local
step sizes over 5 ns.

To view the saved comparisons, run
``python -m examples.dgtd.microstrip_patch.plot``. Open
``figures/microstrip_patch/mesh.png`` to inspect the feed, then check
``reflection.png`` and ``patterns.png``. To regenerate the results, run
both solvers and plot their outputs. Omit ``--gpu 0`` for CPU runs.

.. code-block:: console

   python -m examples.dgtd.microstrip_patch.run_dgtd --gpu 0
   python -m examples.dgtd.microstrip_patch.run_fdtd --gpu 0
   python -m examples.dgtd.microstrip_patch.plot --runs runs/microstrip_patch

.. figure:: ../../examples/dgtd/microstrip_patch/figures/mesh.png
   :alt: Antenna plan and the COMSOL, gprMax FDTD and gprMax DGTD port cross-sections.

   The feed lies at the cross in the top view. The circles in the three
   port views mark the specified radii of the pin and shield bore.
   The COMSOL view joins the corner vertices of the cubic mesh.
   The DGTD view traces the quadratic edges of the solved mesh.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/reflection.png
   :alt: Input reflection for COMSOL, gprMax FDTD and gprMax DGTD across 3 to 5.5 GHz.

   The solvers report reflection at the same feed plane and 50 Ω
   reference impedance. The lowest sampled reflection is −35.36 dB at
   3.700 GHz in COMSOL, −20.93 dB at 3.700 GHz in gprMax FDTD and
   −28.39 dB at 3.725 GHz in gprMax DGTD. Over all 23 frequencies
   the RMS difference in complex reflection from COMSOL is 0.0761
   for gprMax FDTD and 0.0972 for gprMax DGTD.

COMSOL used 145,023 tetrahedra after three refinements at 3.7 GHz.
Repeating six samples on the preceding mesh gave a maximum change
in complex :math:`S_{11}` of 0.00084 near the minimum and a change of
0.01170 at 5.5 GHz.
The :download:`mesh comparison <../../examples/dgtd/microstrip_patch/results/summary.json>`
lists each check.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalisation at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.69% for gprMax
   FDTD and 0.45% for gprMax DGTD. The
   :download:`angular samples <../../examples/dgtd/microstrip_patch/results/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../examples/dgtd/microstrip_patch/results/s11.csv>`
   include the finer sweep around resonance.

.. _dgtd-inset-refinement:

Refine the mesh around an inset feed
------------------------------------

Compare a fine mesh with the same model after :ref:`automatic refinement
<dgtd-mesh-refinement>`. Two narrow slots flank the feed strip. Check
where the pilot adds resolution and how the local changes affect the
smallest stable time step.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/pilot.png
   :alt: Inset-fed patch, pilot marks and selected open PEC edges

   The pilot found both inner ends of the feed slots. The dashed boxes
   count hits after the solve.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/mesh.png
   :alt: Original and automatically refined meshes around the two slots

   In this archived example the local element count more than tripled.
   The entire mesh grew by 5.7% and the smallest step decreased from
   0.0314 to 0.0186 ps.

To repeat the comparison on CUDA, run both commands from the
directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.mesh_refinement.run_dgtd --gpu 0
   python -m examples.dgtd.mesh_refinement.plot --runs runs/mesh_refinement

.. _dgtd-horn:

Check a WR-90 horn
------------------

The standalone driver in ``examples/dgtd/horn/run_dgtd.py`` defines a
22.86 × 10.16 mm air-filled rectangular feed and a 30 mm linear flare ending
at a 42 × 32 mm aperture. The dominant mode propagates along +z,
with its E-plane in yz and H-plane in xz. The DGTD eigenmode port solves the aperture on its triangular mesh
and uses a matched guide for termination. These commands run the broadband 3 ns models and
store complex feed reflection from 8 to 12 GHz and full-sphere patterns at
8, 9, 10, 11 and 12 GHz. The commands use Cython/OpenMP. Add ``--gpu 0`` to the first command for CUDA.

.. code-block:: console

    python -m examples.dgtd.horn.run_dgtd --output runs/horn
    python -m examples.dgtd.horn.plot --dgtd runs/horn/dgtd.h5

.. figure:: ../../examples/dgtd/horn/figures/patterns.png
   :alt: Principal cuts of the radiation pattern from the WR-90 horn.

   Compare the two principal planes at the same frequency and angle.

The standalone model fits the PEC walls with Gmsh triangles.

The full Yee
reference uses 0.635 × 0.635 × 1 mm cells and a staircase flare. Its open
aperture at the last axial cell is 41.91 × 31.75 mm. Its legacy
``VirtualWaveguide`` clears the feed-width column behind the port.
In the DG and FEM models
the finite feed has a PEC back and exterior air behind it. These differences
matter when comparing a deep reflection minimum or a rear radiation null.

The archived Yee reference uses automatic tracking with midpoint
refinement. The solver added 16 mode solves and kept 24 propagating
anchors. All 41 reflection samples passed the coefficient and power
checks. The lowest sampled :math:`S_{11}` occurs at 8.4 GHz in all three
solvers, with −40.61 dB for FDTD, −40.20 dB for DGTD and −39.34 dB for
COMSOL.

The COMSOL RF reference uses quadratic Nédélec fields, cubic geometry
and a spherical PML. Adaptive refinement at 8.4 GHz sets the mesh for
the ten-frequency sweep. The comparison uses absolute directivity and
the common feed reference plane. See ``examples/dgtd/horn`` for the 5°
cuts, complex reflection, mesh checks and solve times.

.. _dgtd-cad-antennas:

From CAD to a radiation pattern
===============================

These two examples use :doc:`CAD` to build an antenna and pass the same
assembly to ``g.DGTDDomain``. Use ``run.py`` to build the model and run
the solver, or ``plot.py`` in the example workspace to redraw the saved
comparison. Install ``gprMax[cad,dgtd]``.
Add ``--geometry-only`` to inspect the model first, or ``--gpu 0`` to
solve on the first CUDA device. The geometry preview uses Matplotlib
or PyVista when available.

The default models use P2 fields and four levels of local time stepping.
A closed surface in air records the fields for the
:doc:`near-field to far-field transform <DGTD_NTFF>`.
The xz and yz cuts run from −180° to +180° in 3° steps. Zero points
along *+z*. Positive angles turn towards *+x* in the xz plane and
*+y* in the yz plane. Each solver uses its total radiated power to
calculate directivity in dBi. The CSV files retain values below the
−24 dBi plot limit.

Both scripts save ``reflection.csv`` and ``cuts.csv``. To redraw the
supplied plots without running either solver, see :ref:`dgtd-examples`.
The SIW plotter accepts ``--dgtd DIR`` to read both CSV files from
a new run.

.. _dgtd-bent-loop:

Loop antenna
------------

We compare the reflection and radiation patterns of a loop antenna in
DGTD and COMSOL RF. The reflection sweep covers 2 to 4.25 GHz.
The :doc:`bend operation <CAD_modelling>` forms a 2.76 mm diameter wire
into a loop of radius 16.56 mm. A box trims the ends to leave a
3.312 mm feed gap. Both solvers use a 50 Ω reference.

.. figure:: ../../examples/dgtd/loop_antenna/figures/reflection.png
   :align: center
   :alt: Loop antenna reflection in DGTD and COMSOL RF.

   The lowest sampled reflection is −6.51 dB at 3.130 GHz in DGTD
   and −6.33 dB at 3.125 GHz in COMSOL. The circles mark COMSOL samples.

:download:`Python script <../../examples/dgtd/loop_antenna/run.py>` ·
:download:`Instructions <../../examples/dgtd/loop_antenna/README.md>` ·
:download:`Saved comparison <../../examples/dgtd/loop_antenna/results/comparison.npz>` ·
:download:`Plot script <../../examples/dgtd/loop_antenna/plot.py>` ·
:download:`COMSOL script <../../examples/dgtd/_shared/antenna_comsol.py>`

.. figure:: ../../examples/dgtd/loop_antenna/figures/patterns.png
   :align: center
   :alt: Loop antenna directivity in the xz and yz planes from DGTD and COMSOL.

   DGTD and COMSOL RF directivity at 2.5, 3.0, 3.125 and 3.5 GHz.
   The top row shows xz cuts and the bottom row shows yz cuts.
   The peak directivities differ by at most 0.019 dB across the eight cuts.

Run ``python -m examples.dgtd.loop_antenna.plot`` to redraw the two
comparisons and the :ref:`feed mesh <dgtd-loop-mesh>` from saved data.
To repeat the DGTD solve, run ``python -m examples.dgtd.loop_antenna.run``.

.. _dgtd-siw-slot:

Feed a slotted SIW antenna through a microstrip taper
-----------------------------------------------------

Two rows of vias connect the lid to the ground plane of a
substrate-integrated waveguide (SIW). A third row shorts the far end.
The microstrip widens from 2.46 to 4.592 mm over a 9.84 mm taper.
An offset slot interrupts the transverse surface current in the lid
and lets the guide radiate.

.. figure:: ../../examples/dgtd/siw_slot_antenna/figures/geometry.png
   :align: center
   :width: 85%
   :alt: A tapered strip and slotted lid above two rows of vias and a shorted end.

   The top conductor is a single CAD sheet. The 7.38 × 0.82 mm slot
   lies 1.476 mm from the guide centreline. The view shows the 22 vias
   through the board, with the port backing omitted.

The 29.11 × 10.66 × 1.312 mm FR-4 board has :math:`\epsilon_r=4.3` and
a constant conductivity of 0.04784 S/m. The corresponding loss tangent
is 0.02 at 10 GHz. The ground, lid and vias are PEC.

A :ref:`matched waveguide port <dgtd-matched-port>` launches the fundamental
microstrip mode along *+x*. The reference plane lies at the board edge,
4.10 mm before the taper. The aperture spans the FR-4 and air above it.
The tangential electric field vanishes on both sides of the strip.
The exterior has a 0.41 mm PEC backing behind the aperture.

.. code-block:: console

   python -m examples.dgtd.siw_slot_antenna.plot
   python -m examples.dgtd.siw_slot_antenna.run --very-coarse --field-order 3

:download:`Python script <../../examples/dgtd/siw_slot_antenna/run.py>` ·
:download:`Instructions <../../examples/dgtd/siw_slot_antenna/README.md>` ·
:download:`Modal reflection <../../examples/dgtd/siw_slot_antenna/results/reflection.csv>` ·
:download:`Angular cuts <../../examples/dgtd/siw_slot_antenna/results/cuts.csv>`

Compare DGTD and CST
^^^^^^^^^^^^^^^^^^^^

Both solvers excite only the fundamental microstrip mode. The taper is
4.10 mm from the input plane, close enough for higher-order fields to
reach the port. DGTD extends the meshed cross section into a matched
guide. Its PML absorbs outgoing propagating modes and evanescent fields
decay along the guide. ``modes=(1,)`` selects the coefficient to measure
without restricting the returning field to that mode.

To approximate this termination at the same input plane, the CST
waveguide port retains **six modes** and excites mode 1. CST solves
86 frequencies directly and adapts the mesh at 10.12 GHz and 9 GHz.
The final mesh contains 166,714 tetrahedra.

.. figure:: ../../examples/dgtd/siw_slot_antenna/figures/reflection.png
   :align: center
   :alt: DGTD and CST reflection at the microstrip input of the SIW antenna.

   The vertical axis shows :math:`20\log_{10}|b_1/a_1|` at the board
   edge. The CST minimum is −12.40 dB at 10.12 GHz, one DGTD frequency
   step above the DGTD minimum.

.. figure:: ../../examples/dgtd/siw_slot_antenna/figures/patterns.png
   :align: center
   :alt: DGTD and CST directivity in the xz and yz planes.

   At 9 GHz the rms differences are 0.66 dB in the xz plane and
   0.32 dB in the yz plane. At 10, 10.18 and 11 GHz every cut agrees
   within 0.23 dB rms.

:download:`Saved comparison <../../examples/dgtd/siw_slot_antenna/results/comparison.npz>` ·
:download:`SIW plotter <../../examples/dgtd/siw_slot_antenna/plot.py>` ·
:download:`CST script <../../examples/dgtd/siw_slot_antenna/run_cst.py>` ·
:download:`Plot script <../../examples/dgtd/_shared/plot_antenna_comparison.py>`

Check local mesh resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The DGTD example uses the very coarse preset with local refinement
at the metal edges. With P2 fields, reducing the target from 0.45 mm
to 0.15 mm moves the minimum from 10.06 to 10.10 GHz. The rms
difference in reflection magnitude falls from 1.35 to 0.59 dB over
the 80 common frequencies. A 0.10 mm target gives 0.48 dB rms.
All three runs start from 51,773 tetrahedra and use two refinement
passes with Q2 geometry.

.. figure:: ../../examples/dgtd/siw_slot_antenna/figures/mesh.png
   :align: center
   :alt: Taper and slot before refinement and after each pass with a 0.15 mm edge target.

   Both passes use the 0.15 mm target. The mesh grows from 51,773
   to 71,635 and then 72,336 tetrahedra, including the matched guide.
   The slot boundary has 16, 88 and 92 edges at the three stages.

.. figure:: ../../examples/dgtd/siw_slot_antenna/figures/edges.png
   :align: center
   :alt: Final P2 meshes with 0.45, 0.15 and 0.10 mm local edge targets.

   All three P2 runs use the same very coarse starting mesh.
   The default local edge target is 0.15 mm.

The plotted DGTD result uses P3 fields on the same 72,336-tetrahedron
mesh as the P2 run with the 0.15 mm target. Its sampled minimum is
−12.87 dB at 10.10 GHz. The rms difference from CST is 0.36 dB, with
a maximum difference of 1.05 dB at 10.04 GHz. The P2 run with a
0.10 mm target uses less than half the field and refinement time and
differs from P3 by 0.079 dB rms over all 201 DGTD frequencies.
