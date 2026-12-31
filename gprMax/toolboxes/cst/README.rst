Run a CST project with DGTD
===========================

If your educational CST license limits a simulation to two CPU cores,
you can keep modelling in CST and use the gprMax DGTD solver for the
calculation. With a supported NVIDIA GPU, you can accelerate the solve
using CUDA. Open the project in CST afterwards to inspect the results.

Install gprMax with Gmsh and save your self-contained 3D **HF Frequency
Domain** tetrahedral project as a ``.cst`` file. You can keep its current
name. The examples use ``model.cst`` as a placeholder for your file name
or path.

.. important::

   You still need a valid CST front-end license to create or open projects
   and view results in CST. **We do not guarantee agreement between CST
   and DGTD results.**

Command line
------------

Preview the model and DGTD settings with ``--inspect``. Omit this flag
to run the simulation.

.. code-block:: console

   python -m gprMax.toolboxes.cst model.cst --inspect
   python -m gprMax.toolboxes.cst model.cst

The second command runs on the CPU. For the first CUDA device, use
``python -m gprMax.toolboxes.cst model.cst --gpu 0`` or
``run_project("model.cst", gpu=0)`` in Python. On Windows, if CUDA
cannot find ``cl.exe``, run the command in Visual Studio Developer
PowerShell with your gprMax environment active.

Open your original project in CST to view the results. The toolbox
leaves the ``.cst`` file unchanged and places the results beside it in
a folder with the same name, without the extension. For example,
``antenna.cst`` uses ``antenna/``. The example project ``model.cst`` uses
the following two subfolders.

* ``model/Result/`` contains the files that CST reads.
* ``model/DGTD/`` contains the solver files and ``convergence.json`` for
  each transient. A multiport sweep has one subfolder per excitation.

If either folder already exists, the run stops before meshing. Use
``--output trial.cst`` or ``target="trial.cst"`` in Python to create a
separate copy with results in ``trial/``. Choose an unused name.

DGTD simulation settings
------------------------

The toolbox reads the geometry, materials, boundaries, frequency band,
excitations and supported monitors. It uses the saved uniform sweep when
available. **DGTD ignores CST's mesh adaptation, simulation duration
and stopping criteria.** It builds a new tetrahedral mesh and sets its
own time step and convergence checks.

Time limit and early stopping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run ``python -m gprMax.toolboxes.cst model.cst --inspect`` and read
``time_limit_s`` for the maximum simulated time in seconds. Early stopping can
shorten the run. In ``convergence.json``, ``time_s`` gives the final
simulated time and ``reason`` records ``converged``, ``time_window`` or
``disabled``.

By default, the toolbox uses **the larger of two time limits**.
The ``automatic_limits`` section of ``--inspect`` reports both in seconds.

* **Pulse duration** (``pulse_limit_s``). The toolbox constructs a reference
  bandpass pulse from the project frequency range and allows 20 pulse
  widths. One width is twice the delay to the pulse centre plus one
  reference sampling interval. DGTD sets its own time step from the mesh.
* **Travel time** (``domain_limit_s``). The toolbox allows 20 round trips
  along the diagonal of the full physical domain. The diagonal includes
  the surrounding air and excludes the PML. Symmetry cuts leave this
  distance unchanged. Use ``--round-trips 30`` or ``round_trips=30`` to
  allow 30 round trips.

For example, the pulse limit for a 2 to 3 GHz band is **74.424 ns**.
If one round trip takes 1.6 ns, 20 trips take 32 ns and the pulse
limit applies. If one trip takes 15 ns, the limit rises to **300 ns**.

The toolbox estimates one round trip as ``2 * diagonal_m * travel_index / c``,
where ``c`` is the speed of light in vacuum. It uses the largest estimated
refractive index among the bulk materials present, with a minimum of 1.
For each material it takes the square root of the product of the largest
relative permittivity and permeability components. The estimate includes
the static contributions of Debye and Lorentz poles. Loss, Drude terms
and resonant decay can affect the time a particular model needs.

After the excitation decays, DGTD checks the residual field energy and
the relative change in the complex discrete Fourier transform (DFT).
The nominal check interval is half a period at the lower band edge,
or **0.25 ns** at 2 GHz. DGTD rounds the interval up to a whole
number of time steps. Both tests must pass at three successive checks
by default.

An explicit duration overrides both estimates. To request the full 20 ns,
use ``--duration-ns 20 --no-convergence`` or ``duration=20e-9, energy_db=None``.
With early stopping enabled, 20 ns is an upper limit.

Default settings
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 27 27 46

   * - Command line
     - Python argument
     - Default
   * - ``--duration-ns``
     - ``duration`` (s)
     - ``None`` selects the longer of 20 pulse widths and the round-trip estimate.
   * - ``--round-trips``
     - ``round_trips``
     - 20 round trips along the domain diagonal.
   * - ``--energy-db``
     - ``energy_db``
     - −40 dB, or ``1e-4`` of the peak sampled energy.
   * - ``--dft-tolerance``
     - ``dft_tolerance``
     - ``1e-3`` maximum relative change in the complex DFT.
   * - ``--consecutive``
     - ``consecutive``
     - 3 successive checks meeting both thresholds.
   * - ``--no-convergence``
     - ``energy_db=None``
     - Early stopping is enabled. This option disables it.
   * - ``--refinements``
     - ``refinements``
     - 0 local refinement passes. Options are 0, 1 or 2.
   * - ``--fixed-feed-mesh``
     - ``feed_refinement=False``
     - Local feed sizing is enabled independently of ``refinements``.
   * - ``--max-size-mm``
     - ``max_size`` (m)
     - ``None`` selects an automatic maximum size from the band and boundary spacing.
   * - ``--order``
     - ``order``
     - 2 (quadratic field polynomials).
   * - ``--pml-mm``
     - ``pml`` (m)
     - 20 mm (``0.020`` m).
   * - ``--points``
     - ``points``
     - Saved uniform sweep covering the band, otherwise 51 points.
   * - ``--angular-step``
     - ``angular_step``
     - 5 degrees for far-field samples.
   * - ``--precision``
     - ``precision``
     - ``"native"``.
   * - ``--gpu``
     - ``gpu``
     - ``None`` selects the CPU. Use ``0`` for the first CUDA device.

Changing the settings
---------------------

This command allows one local mesh refinement pass and limits the
simulation to 20 ns. It requires four successive checks at −50 dB
residual energy or less and a relative DFT change of at most ``5e-4``.

.. code-block:: console

   python -m gprMax.toolboxes.cst model.cst --output trial.cst --refinements 1 --duration-ns 20 --energy-db -50 --dft-tolerance 5e-4 --consecutive 4

Python
------

Use ``run_project("model.cst")`` for the default run. The script below
prints the automatic time limit before applying the same overrides as
the command above. Choose one method per output name. Python takes
durations in seconds and lengths in metres.

.. code-block:: python

   from gprMax.toolboxes.cst import read_project, run_project, transient_settings

   model = read_project("model.cst")
   limit, policy = transient_settings(model)
   print(f"Default time limit {limit * 1e9:.3f} ns")
   run_project(
       "model.cst", target="trial.cst",
       refinements=1, duration=20e-9,
       energy_db=-50, dft_tolerance=5e-4, consecutive=4,
   )

Run ``python -m gprMax.toolboxes.cst --help`` for all options.

Supported inputs and limits
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 17 43 40

   * - Feature
     - Supported
     - Unsupported
   * - Project
     - Saved parameters and declarative history for a 3D tetrahedral frequency-domain project
     - Time-domain or hexahedral models, live sweeps, VBA execution and 2D models
   * - Geometry
     - Bricks, straight picked Z-face extrusions, solid spheres and axis-aligned circular cylinders
     - General CAD import, Boolean operations and tapered or twisted extrusions
   * - Materials
     - Vacuum, PEC, isotropic or diagonal media, density, conductivity, Debye, Lorentz or Drude electric dispersion and impedance walls
     - Rotated tensors, magnetic dispersion, rough and coated conductors
   * - Boundaries
     - Expanded open faces with uniform clearance in vacuum and selected modal symmetry planes
     - Periodic boundaries, asymmetric background spacing and Floquet ports
   * - Excitation
     - Matched waveguide ports, discrete edge and rectangular face ports, a single voltage drive, passive RLC loads or a linear plane wave
     - Mixed modal and discrete S-matrices, current ports, arbitrary circuits and automatic de-embedding
   * - Results
     - S-parameters and supported in-band frequency monitors for electric fields, magnetic fields and far fields
     - Time monitors, monitor subvolumes and gain or efficiency export

Checking imported materials
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open ``materials.json`` in each DGTD run directory to check the properties
used in the solve. Diagonal media use the global Cartesian axes in x, y, z
order. The importer reads supported electric poles directly. For sampled
data, enter loss as a positive value in CST. Magnetic fits can use only
constant permeability and magnetic conductivity.

For fitted properties, ``electric_fit`` and ``magnetic_fit`` record the
frequency range in Hz and the largest errors over the samples used.
The importer rejects a passive fit if the relative complex error exceeds
2% or the scaled loss error exceeds 10% at any sample. The loss error is
the absolute difference in loss divided by the greater of the specified
loss and 1% of the magnitude of the complex property.
