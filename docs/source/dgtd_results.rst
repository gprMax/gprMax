**********************************************
Read antenna reflection and radiation patterns
**********************************************

Use the file from :doc:`dgtd_antenna` to check the feed and compare
radiation cuts. The patch example shows how to repeat the measurement
when a dielectric substrate shifts the resonance.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-read-monopole:

Inspect the output
==================

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
Check both ``power_wave_valid_S`` and ``coefficient_valid_S``. For radiation, read
the two polarization components, combine their magnitudes and scale each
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
mode tracking used 19,665 physical tetrahedra and 12,240 in the matched
guide. It recorded 14,911 samples over 1.2 ns. All seven requested
frequencies passed both validity checks, with :math:`S_{11}` of −8.16 dB
at 6 GHz. The exact mesh and time step may vary with the Gmsh version.

An earlier run of the separate
:download:`monopole benchmark <../../examples/dgtd/coaxial_monopole/run_dgtd.py>`
used a physical feed section with a PML termination. Its pilot accepted
a mesh of 23,671 tetrahedra. The reflection of −8.15 dB at 6 GHz
corresponds to 15.3% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`. The rest
of the incident power enters the device. For the current matched feed,
see the :ref:`refinement example <dgtd-monopole-refinement>`.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.
Mode tracking can add samples outside the measurement band. For example,
the 18 GHz sample in this benchmark fails the power check. All seven
requested frequencies from 3 to 6 GHz pass both masks.

To view the pattern from the arrays above, plot one curve per frequency.
Zero dB marks the strongest direction of each cut. This plot compares
pattern shape. Absolute gain requires a power normalization.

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
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.55 dB for FDTD and 0.050 dB for
DGTD. Each radiation cut is normalized to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.59%, 27.14% and 9.31% for FDTD and 0.135%, 0.175% and 0.241% for DGTD.
The :download:`mesh comparison <../../examples/dgtd/coaxial_monopole/results/summary.json>`
records three adaptive refinements at 6 GHz and checks at all three
radiation frequencies.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Magnitude and unwrapped phase of monopole S11 from 3 to 6 GHz.

   Monopole :math:`S_{11}` at the 50 Ω feed plane. The seven frequencies
   are identical for COMSOL, gprMax FDTD and gprMax DGTD.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole.png
   :alt: Normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Normalized electric-field magnitude in the :math:`\phi=0^\circ`
   plane at 3, 4.5 and 6 GHz.

Inspect the :download:`complex reflection samples <../../examples/dgtd/coaxial_monopole/results/monopole_s11.csv>`,
:download:`angular samples <../../examples/dgtd/coaxial_monopole/results/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../examples/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv>`.

A microstrip patch antenna on a finite substrate
=================================================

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
The pilot refined the P2/Q2 model from 32,267 to 34,054 tetrahedra,
including 3,872 curved elements. The LTS-AB3 solve used four local
step sizes over 5 ns. Run either gprMax solver from the repository root.

.. code-block:: console

   python examples/dgtd/microstrip_patch/run_dgtd.py --gpu 0
   python examples/dgtd/microstrip_patch/run_fdtd.py --gpu 0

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
   −38.48 dB at 3.725 GHz in gprMax DGTD. Over all 23 frequencies
   the RMS difference in complex reflection from COMSOL is 0.0761
   for gprMax FDTD and 0.0768 for gprMax DGTD.

COMSOL used 145,023 tetrahedra after three refinements at 3.7 GHz.
Repeating six samples on the preceding mesh gave a maximum change
in complex :math:`S_{11}` of 0.00084 near the minimum and a change of
0.01170 at 5.5 GHz.
The :download:`mesh comparison <../../examples/dgtd/microstrip_patch/results/summary.json>`
lists each check.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalization at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.69% for gprMax
   FDTD and 0.39% for gprMax DGTD. The
   :download:`angular samples <../../examples/dgtd/microstrip_patch/results/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../examples/dgtd/microstrip_patch/results/s11.csv>`
   include the finer sweep around resonance.
