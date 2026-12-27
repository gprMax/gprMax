===================================================
PEC versus copper rectangular-waveguide eigenmodes
===================================================

This example builds the same short rectangular TE10 waveguide twice. The
first guide uses ideal PEC walls. The second assigns a fitted copper
``SurfaceImpedance`` ID directly to the same four ordinary ``Box`` objects.

Both port windows extend one cell into the opaque walls beyond the air
aperture. This keeps the copper surfaces inside the port's PEC rim, so their
impedance and loss remain in the modal solve. A window ending exactly on a
wall would replace that wall's modal boundary condition with PEC.
The 130–150 GHz measurement band uses a 32 GHz transition on each side.
The 98–182 GHz excitation thus stays between the first two guide cutoffs,
near 94 and 187 GHz, throughout automatic mode tracking.

Three finite-conductivity effects are visible in the output.

* the impedance-aware FDFD solve returns a complex effective index.
* :math:`-k_0\operatorname{Im}(n_\mathrm{eff})` gives positive conductor
  attenuation under gprMax's :math:`e^{-j\beta x}` convention.
* tangential :math:`E_z` is zero at a PEC side wall but small and non-zero at
  the copper wall.

Run
===

Run from the directory containing ``examples/`` with gprMax installed.

.. code-block:: console

    python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py --threads 4
    python examples/features/impedance_surface/rectangular_waveguide_comparison/plot_results.py

To inspect the FDFD modal fields first, run the geometry preview.

.. code-block:: console

    python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py --geometry-only --threads 4

The full run writes ``pec_rectangular_waveguide.h5`` and
``copper_rectangular_waveguide.h5``. Both runs also write independently scaled
vector-field figures named ``*_eigenmode_fields.png``. ``plot_results.py``
writes ``rectangular_waveguide_eigenmode_comparison.png`` and prints the
140 GHz effective indices, copper attenuation, and peak wall-to-centre field
ratios.

With the default geometry and double precision, the 140 GHz effective index
was 0.743936 for PEC and :math:`0.744182 - 0.000213438j` for copper.
The inferred copper attenuation was 5.43967 dB/m. The peak wall-to-centre
electric-field ratio was zero for PEC and 0.000241457 for copper.

Both ports request nine modal anchors. With ``tracking="auto"`` and
``midpoint_refinement=True``, the reference run used 18 anchors for PEC
and 21 for copper. The plot uses the valid in-band anchors from each
run and compares both guides at the requested 140 GHz anchor. The
S-parameter CSV keeps the same five frequencies for each guide.

.. image:: figures/comparison.png
   :alt: Effective index, attenuation and tangential field for copper and PEC walls

Material syntax
===============

The fit range is mandatory for a
metal preset, while ``fit_order='auto'`` selects the smallest order meeting
the requested tolerance. A geometry-only run always writes the fit diagnostic.
``plot_fit=False`` suppresses that diagnostic during a full FDTD run, while
``plot_fit=True`` writes it for both run types.

.. code-block:: python

    scene.add(gprMax.SurfaceImpedance(
        id='copper_wall',
        preset='copper',
        fit_frequency_range=(80e9, 200e9),
        fit_order='auto',
        fit_tolerance=2e-3,
        plot_fit=True,
    ))
    scene.add(gprMax.Box(
        p1=lower,
        p2=upper,
        material_id='copper_wall',
        averaging='n',
    ))

The same inputs can be given in a hash file.

.. code-block:: text

    #surface_impedance: copper_wall preset copper 80e9 200e9 auto 2e-3 y
    #box: x0 y0 z0 x1 y1 z1 copper_wall n

Dependencies and caveats
========================

The gprMax environment supplies NumPy, h5py, Matplotlib, and the gprMax
runtime. This example uses 3-D CPU double precision.

Here each surface-impedance ID represents the boundary of a volume.
The four ``Box`` walls use the same ID.

The copper preset is the thick, smooth, non-magnetic 293 K good-conductor
model over the explicitly fitted RF band. It is not an optical, thin-film,
roughness, plating, alloy, or temperature-dependent copper model.

This example ends its walls one retained cell before each x PML, and the
110 ps record ends before an end reflection can return to a receiver. It
demonstrates the local wall law. Uniform impedance walls can extend through
longitudinal PML or a matched port under the host-material and coverage
requirements in the surface-impedance guide. See the
`matched port example <../matched_port_2d/README.rst>`_ for a driven guide.

The two modal-field PNGs choose their own colour/vector scales. Use the
normalized receiver trace in the combined comparison for the quantitative
non-zero tangential-field demonstration.
