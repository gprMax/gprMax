********************************
Time integration and convergence
********************************

Standalone time stepping
========================

Solve
-----

With the mesh settings in place, ``g.run`` builds the model and advances
the electric and magnetic fields. ``TimeWindow(time=1.2e-9)`` records
1.2 ns of the :ref:`monopole response <dgtd-antenna>`. The solver chooses
its internal time step from the mesh, material
properties and field order. Extending the time window gives a longer
record and more steps. If a changed antenna rings for longer, repeat the
run with a longer window and check that its spectrum has settled.

For a first run, you can omit ``DGTDSolver``. A standalone domain uses
P2 fields, with ten values per component and tetrahedron. On generated
meshes the default :ref:`geometry order <dgtd-geometry-order>` is then
quadratic. For a field convergence study, reuse a fixed ``.msh`` file
and vary ``field_order``. Standalone DGTD supports P1 through P6.
Use P1 through P4 for comparisons with a DGTD subgrid.

The default ``time_integrator="auto"`` selects third-order Adams–Bashforth
with local time stepping (``"lts-ab3"``). A fine feed gap can then take
several steps while a larger tetrahedron in the surrounding air takes
one. The following declaration makes the standalone defaults explicit.

.. code-block:: python

   domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", lts_levels=4))

The standalone solver assigns each tetrahedron the largest allowed step
from :math:`h,2h,4h,8h`, subject to its local stability limit. With four
levels (the default for LTS), these are :math:`\Delta t/8,\Delta t/4,\Delta t/2,\Delta t`
relative to the standalone output interval. A mesh can leave some levels
empty. Both sides of each TF/SF or modal launch sheet, the measurement
plane, the active backing PML and all terminal gaps use :math:`h`.
This applies to physical feed sections and matched extensions, hard and
resistive voltage sources, transmission lines and rational loads.
Set ``lts_levels`` from 1 to 4. One level gives uniform AB3. You can
also select ``time_integrator="ab3"`` or fourth-order Runge–Kutta
(``"rk4"``) for a uniform step. The default DG Courant factor is 0.25
for both AB3 methods and 0.75 for RK4. See :ref:`dgtd-curved-cfl` for
the geometric limit and :ref:`dgtd-subgrid-integrator` for a Yee host.

In the standalone HDF5 file, ``/dgtd`` records the fine step in
``integration_dt`` and the output interval in ``dt``. With
``lts_levels=L`` the output interval is :math:`2^{L-1}h` even if all
elements need the fine step. Set ``TimeWindow(time=...)`` to compare
the same physical duration across level counts. Reducing the number
of levels gives more frequent samples for a given fine step.

The ``lts_levels`` attribute records the configured limit for local
stepping. The ``element_time_stride`` dataset lists the actual step
multipliers in mesh order and ``slow_tetrahedra`` counts entries greater
than one. Compare the complex port amplitudes and ``time_loop_seconds``
with the RK4 result on the same mesh. A small slow group may save too
little work to cover the trace and history updates.

Both standalone and subgrid results store the resolved model in
``/dgtd``. Compare ``mesh_sha256``, ``order``, ``geometry_order`` and
``time_integrator`` first. The
``constitutive_axes_xyz`` attribute lists the three material laws and
their poles for each physical volume. The ``boundaries`` attribute maps
surface names to wall or interface IDs. For an impedance wall,
``impedance_sha256`` identifies its fitted model and the
``impedance_models`` dataset contains the coefficients. Changing a fit
can change the response even when the mesh and wall names are identical.
The ``testing/dgtd/compare_integrators.py`` script checks these attributes
and the physical recording window before comparing benchmark outputs.

Configure early stopping
------------------------

Standalone DGTD and FDTD runs use the full ``TimeWindow`` unless you add
a convergence policy. To stop when the field energy falls 30 dB below its
sampled peak, add this line before ``g.run``.

.. code-block:: python

   scene.add(g.Convergence())

The solver evaluates :math:`10 \log_{10}(U/U_{\max})`, where
:math:`U_{\max}` is the largest field energy measured at a checkpoint.
By default, the energy must stay at or below 0.1% of that peak for three
consecutive checks after the excitation decays. The solver still computes
the spectra you request for ports and far fields.

To wait for a further 10 dB of decay, replace the line above with
``scene.add(g.Convergence(energy_db=-40))``. For a DGTD-only input,
you can also put the policy on the solver. Specify it in one place.

.. code-block:: python

   domain.add(g.DGTDSolver(convergence=g.Convergence(energy_db=-40)))

See :ref:`shared-convergence` for a worked example and an optional
check on the receiver spectrum.

The solver integrates electric and magnetic field energy over the mesh.
For dipoles and driven terminals, an explicit stop time delays
eligibility through the gate. Otherwise the solver checks the applied
Runge–Kutta stages and Adams–Bashforth intervals, including pulses between
recorded samples. The modal drive check combines the spatial contributions of each launched mode before estimating
its decay. A weak delayed drive can therefore keep a run active.
A disabled generator leaves its passive load in place without extending
the gate.

Passive networks must discharge their capacitor and pole states, even
when the terminal has no output request. Dispersive materials and
impedance walls must also decay. At each checkpoint gprMax compares
each stored state block's squared norm with its own previous maximum.
Use a fixed duration for an active network. A requested snapshot
delays stopping until its output time. The default check interval is one
period of the lowest positive frequency from the port, transform or
active analytical source. For an impulse or sampled waveform without
a frequency monitor, give the interval in seconds, for example
``scene.add(g.Convergence(interval=1e-10))``.

In the HDF5 file, ``Iterations`` gives the number of samples actually recorded.
``dgtd/convergence`` records the stop reason, requested and completed sample
counts, checkpoint times, field energy (``field_energy_J`` in 3D or
``field_energy_J_per_m`` in 2D) and the relative energy. The final
sample is checked even if it lies between regular checkpoints.
Port spectra and receiver histories use the completed record. A tapered NTFF
window keeps the weights defined by the requested maximum duration. For
bounded transients, a rectangular window makes the convergence comparison
particularly easy to interpret.

To run on CUDA, pass ``gpu=[0]`` to ``g.run`` for device zero.
See :doc:`accelerators` for installation and the :ref:`monopole
<dgtd-monopole-gpu>` for a complete call.

.. _dgtd-subgrid-integrator:

Time steps and field order
==========================

The :ref:`first model <dgtd-targets>` uses the default full host Courant step.
The DG solver scales its own stability estimate by the ``courant`` argument
of ``DGTDSolver`` (default 0.75). It takes an integer number of fine
substeps in each Yee half step. Smaller elements, a higher polynomial
order, port backing or faster material response can increase that count.
On curved tetrahedra
the empirical :ref:`wave step estimate <dgtd-curved-cfl>` also accounts
for increases in the trace and gradient bounds. Choose P1 through P4
with ``field_order``. The default is P2.

The solver also checks how fast the shared electric edges can
oscillate. For example, a high-permittivity dielectric can slow waves
inside the box while the surrounding Yee cells remain in vacuum. In
that case the edge limit can require extra substeps. The ``/dgtd``
attributes ``edge_dt_limit`` and ``element_dt_limit`` give the interface
and minimum element limits in seconds. The actual
substep ``dt`` can be shorter to satisfy the other limits and divide
the Yee half step evenly.

``DGTDSolver(time_integrator="auto")`` selects local time stepping with
Störmer–Verlet (``"lts-verlet"``) for every DGTD subgrid. For a uniform
DG step, select ``"verlet"``. Both methods support all interface matching
profiles and the same materials, sources, ports, walls and monitors.
Both use alternating fluxes on the four sides of a planar subgrid or the
six faces of a box. The interior DG flux is centred. In 3D a modal
port's backing PML adds local jump damping. A :ref:`planar matched
port <dgtd-2d>` uses a lossless, nondispersive guide fill with the
port line inside the subgrid. The main grid controls the run duration
through ``TimeWindow``.

The first example enables mesh refinement and sets the field order.
To specify the integrator and number of levels explicitly, replace
its ``DGTDSolver`` call with this one.

.. code-block:: python

   subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet",
                            lts_levels=4, mesh_refinement=True))

The default four levels allow DG electric fields and their polarisation
states to advance at :math:`h,2h,4h,8h`. Here :math:`h` is the fine DG
step. The longest local step must fit inside a **Yee half step**.
Choose ``lts_levels`` from 1 to 4. Changing it leaves the host step
and output times unchanged. One level gives uniform Verlet.
:ref:`Joint refinement <dgtd-hp>` preserves the accepted number of fine
steps per Yee half step. Individual elements can change tiers. A
candidate that needs a shorter fine step is rejected.

The shared electric edges and adjacent exterior magnetic samples use
the fine clock. All tetrahedra or triangles sharing a dipole also use
this clock. Moving the source in a scan updates that selection for
each shot, even when the mesh is reused. Magnetic updates include
contributions from all electric groups that touch a face.
Each terminal, including a hard source or a
rational load, keeps its whole gap on the fine step. Both sides of a
local plane-wave sheet also use the fine step. A modal port keeps its
backing and reference plane on this step. The solver includes the face
neighbours of magnetic loss, impedance walls and port backings in the
fine group so each magnetic history advances exactly once per update.

For LTS-Verlet, ``/dgtd/element_time_stride`` gives each element's
electric step multiplier. The ``lts_levels`` attribute gives the configured
limit. The number of elements with a multiplier greater than one is
``slow_triangles`` in 2D and ``slow_tetrahedra`` in 3D. Some levels
may be empty. The solver rounds the fine step count per Yee
half step up to a multiple of the largest active stride. With only
one group the solver uses ordinary Verlet. Neighbour updates and this
rounding can cost more than the larger steps save. Compare accuracy
and elapsed time against ``"verlet"`` on the same mesh.

At large host steps, fast oscillations at the interface can appear at
lower frequencies in the recorded fields. As the estimated interface
bandwidth rises above the host Nyquist frequency, Verlet gradually
increases the filter strength in both directions of the exchange.
The ``exchange_filter_s2`` attribute on ``/dgtd`` records the
coefficient in seconds squared. Zero indicates
that the filter is inactive. See :ref:`dgtd-subgrid-theory` for the
criterion. Validate at the production step. When investigating a suspected
time alias, a supplementary time-step comparison can distinguish a folded
frequency from a physical resonance by changing the sampling frequency.

.. _shared-convergence:

Stopping when the transient has settled
---------------------------------------

Stop on energy decay
^^^^^^^^^^^^^^^^^^^^

In the :ref:`free-space example <solver-shared-model>`, a 3 GHz pulse
excites the model and a receiver records ``Ez``. Set ``TimeWindow`` to
6 ns as an upper bound and add ``g.Convergence()`` before ``g.run``.
The same changes work for FDTD and standalone DGTD.

.. code-block:: diff

   - scene.add(g.TimeWindow(time=1e-9))
   + scene.add(g.TimeWindow(time=6e-9))

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + scene.add(g.Convergence())
   + g.run(scenes=[scene], outputfile="pulse")

The solver integrates field energy over the domain. It stops early if
the energy falls to 0.1% of its sampled peak (−30 dB) or less for three
consecutive checks. You do not need to select any frequencies. Here the
3 GHz source sets the default time between checks to one period, about
0.33 ns, rounded up to a whole number of samples.

Read the stopping reason and sample counts from the output.

.. code-block:: python

    import h5py

    with h5py.File("pulse.h5", "r") as out:
        domain = out["dgtd"] if "dgtd" in out else out
        stop = domain["convergence"].attrs
        print(stop["reason"], stop["completed_samples"], stop["requested_samples"])

The stopping reason is ``converged`` when the checks pass or ``time_window``
when the run reaches its time limit. The solver counts successful checks
only after the excitation decays, ``min_time`` has elapsed and the last
requested snapshot has been taken. A continuous drive generally runs for
the full window.

To control the timing directly, use ``interval`` and ``min_time`` in
seconds. For example, ``g.Convergence(interval=1e-10, consecutive=4,
min_time=2e-9)`` checks every 0.1 ns and requires four passes after
2 ns or the end of excitation, whichever comes later.

Also check the receiver spectrum
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose you want to know whether the recorded ``Ez`` spectrum has
settled at 2, 3 and 4 GHz. Replace ``scene.add(g.Convergence())`` in
the example above with the following call.

.. code-block:: python

   scene.add(g.Convergence(
       dft_tolerance=0.01,
       frequencies=(2e9, 3e9, 4e9),
   ))

``dft_tolerance`` enables the additional test. At each check the solver
compares the cumulative complex DFT of ``Ez`` with the previous value
at each of the three frequencies. The relative change must be at most
1% at every frequency, and the energy must still meet the −30 dB limit.
A phase change counts even if the magnitude stays constant.

The frequency list selects which receiver spectra to compare. The source
still excites the same 3 GHz pulse. The lowest frequency in the list,
2 GHz, sets the default check interval to about 0.5 ns.

The solver checks each recorded receiver component, terminal voltage
and current, and incident and outgoing mode independently. Hard-terminal
current uses completed samples through the preceding interval. A monitor
with zero signal cannot by itself satisfy the DFT test.

For a single driven eigenmode, a nearly zero reflected or transmitted
wave can show large relative changes. At each frequency the solver uses
the larger of the wave amplitude and 0.001 times the incident amplitude
(−60 dB) as the reference. With a 1% tolerance, a wave below that floor
may change by at most 0.00001 times the incident amplitude per check.
This floor affects only the stopping test. The reported S-parameters
retain the measured amplitudes.

For receiver and terminal spectra, specify frequencies in Hz. Otherwise
the solver uses the port or surface transform bins, then the active
analytical source frequencies. With sampled waveforms or impulses and no
frequency monitor, supply ``frequencies`` for the DFT test or an
``interval`` in seconds for energy alone. Port waves and surface
transforms always use their own bins.

Checkpoint cost and output
^^^^^^^^^^^^^^^^^^^^^^^^^^

CUDA and Metal Yee grids compute field energy and source activity on
the GPU, including matched guides and impedance-wall histories. When
DFT checking is enabled, CUDA and native single-precision Metal also
compare surface spectra on the GPU if memory permits a copy of the
previous spectrum. Otherwise the host compares them. The host makes
the stopping decision at each check.

Very short intervals can cost more time than early stopping saves.
The thresholds measure energy decay and, optionally, spectral changes.
If weak late echoes matter, compare with a longer run to assess accuracy.

Read ``Iterations`` for the completed sample count. The HDF5 group
``/convergence`` on FDTD or ``/dgtd/convergence`` on DGTD contains
``reason`` (``converged`` or ``time_window``), requested and completed
counts, frequencies, check times, energy and the pass history. DFT changes
appear only when you enable the spectral test.
The ``energy_db`` attribute stores the threshold in dB. The
``relative_energy`` dataset and ``energy_tolerance`` attribute use linear
energy ratios. See :doc:`output` for the timing of the recorded quantities.

A policy nested inside ``DGTDSolver`` is specific to DGTD and follows
the same frequency inference rules as a scene-level policy.

Use a standalone grid. On FDTD, convergence supports receivers, 3D voltage
terminals, passive networks with optional excitation, eigenmode ports and
rectangular frequency-domain NTFF or KSIR transforms. A 2D Yee voltage
source has no automatic terminal monitor. Add an ``Rx`` to check a trace
or use the bins of a port or frequency transform. Coupled subgrids,
domain-decomposed MPI and active networks require fixed windows.
On Yee grids this restriction also applies to studies, transmission
lines, magnetic frills, SAR, radiometry, time-domain transforms and
pre-recorded incident surfaces. Standalone DGTD can stop early with
studies, lines, frills, SAR or radiometry when a suitable receiver,
terminal or frequency monitor is present.

For radar cross section, both ``NTFFFrequencyTransform`` and
``KSIRFrequencyTransform`` accept ``rcs_incident_floor_db=-40``. This
masks bins with weak excitation relative to the full incident spectrum.
Omitting the setting preserves the Yee nonzero-power check and the DGTD
solver threshold (default −40 dB).

See :ref:`dgtd-time-theory` for stability limits and :ref:`dgtd-subgrid-theory` for the coupled update.

Running a simulation
====================

.. _dgtd-terminal-progress:

Reading the progress log
------------------------

Pass ``log_level=20`` to ``g.run`` for a summary of each model. Check the
physical bounds in metres, element count, geometry order, field order
and field degrees of freedom after meshing. A matched port may add
elements in its auxiliary guide.
The summary separates those elements from the physical domain. For a
study, the header identifies the active case and reports mesh reuse.

The standalone progress bar counts output samples, including the initial
fields at time zero. With local time stepping, one output interval can
contain several integration steps. The terminal shows the number of fine
steps per output interval and the maximum number over the requested run.
For example, an element with stride
``x4`` advances every four integration steps. The terminal lists how many
elements use each stride. In a coupled simulation the progress bar counts
Yee steps. Each DGTD region reports its own substeps per Yee half step.

The FDTD and DGTD progress bars show the latest completed check.
For example, ``E -35.0 dB 2/3`` means that the field energy is 35 dB
below its sampled peak and two consecutive checks have passed. When
you set ``dft_tolerance``, the first check shows ``DFT pending`` while
the solver establishes the reference spectrum. Subsequent checks show
the largest relative change in the complex spectrum.

The time beside the bar estimates the remaining wall time. ``window``
uses the full requested duration and the observed stepping rate.
``ETA`` estimates an earlier stop. After the drive and any waiting
period, the solver estimates how many checks each metric needs to reach
its tolerance. It uses the median slope of the logarithm of each metric
over the latest four to six checks. The slower estimate sets the pace.
The estimate includes the remaining consecutive passes.

If the trend is unclear or the predicted stop falls beyond the requested
window, the bar shows ``window``. A late reflection can change the
estimate. Only measured values determine when the solver stops.

The display runs in a background thread. It reads completed checks on
the CPU and can skip intermediate updates when the terminal is slow.
The GPU still synchronises for the stopping decision. Displaying the
result requires no further device transfer. To log every check with
its simulation time, use ``hide_progress_bars=True, log_level=20``.

When ``Convergence`` ends the run early, the bar closes at the completed
sample count. The summary compares that count with the requested window
and reports the last energy level in dB and, when enabled, the DFT change.
The ``/dgtd/convergence`` group stores the check history. The
``time_loop_seconds`` attribute on ``/dgtd`` measures stepping time
separately from meshing and file output.

Use ``hide_progress_bars=True`` to keep the log without a live bar.
At log levels above 20, use ``show_progress_bars=True`` to request the
bar independently. Geometry previews and internal refinement pilots
have no transient bar. In a distributed solve only rank zero displays it.
