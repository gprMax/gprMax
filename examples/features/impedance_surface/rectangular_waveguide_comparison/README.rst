Measure copper loss between matched ports
=========================================

How much TE10 power reaches the end of a 12 mm rectangular guide?
Run a perfect electric conductor (PEC) control and a fitted copper model
on the same 0.1 mm grid. The two runs use CPU double precision, a common
time-step stability factor of 0.99 and a 350 ps record.

Run and plot
------------

Run from the directory containing ``examples/`` with gprMax installed.
The first command previews the input modes and the copper fit. The
second runs both guides. The third compares their results.

.. code-block:: console

   python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py --geometry-only
   python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py
   python examples/features/impedance_surface/rectangular_waveguide_comparison/plot_results.py

Open ``results/rectangular_waveguide_comparison/rectangular_waveguide_eigenmode_comparison.png``.
The same folder contains ``pec_rectangular_waveguide.h5``,
``copper_rectangular_waveguide.h5``, the S-parameter CSVs and
``*_eigenmode_fields.png``. To keep another run separate, pass
``--output-dir results/trial`` to the solver and ``results/trial`` to
the plotter. Use ``--threads 4`` to run the solver with four CPU threads.

.. image:: figures/comparison.png
   :alt: TE10 transmission and copper loss above the normalized wall field

Read the measurements
---------------------

* Both matched ports gave valid power waves at all five frequencies
  from 130 to 150 GHz. Peak S11 stayed below −85 dB in both guides.
  At 140 GHz S21 was approximately 0 dB for PEC and −0.06528 dB for
  copper.
* Subtract copper S21 in dB from PEC S21 in dB and divide by 0.012 m.
  At 140 GHz the measured attenuation was 5.43991 dB/m. The modal
  estimate from the complex index was 5.43967 dB/m.
* The receivers at x = 8 mm measure the tangential electric field on
  the sidewall and the field at the bore centre. The peak wall-to-centre
  ratio was zero for PEC and 0.000242915 for copper. The plot shows the
  first 160 ps of the two normalized traces.

The port measurement uses ``eigenmode_ports/port2/S``. The plotter
checks ``coefficient_valid_S`` and ``power_wave_valid_S`` at both ports.
It reads the complex index from ``eigenmode_ports/port1/anchor_complex_neff``.
Use the corresponding anchor frequencies when comparing wall materials.
The initial automatic grid had six anchors. Midpoint refinement retained
15 anchors for PEC and 17 for copper. The 140 GHz band centre belongs
to both grids.

Place the walls and ports
-------------------------

The four ``Box`` walls surround a 1.6 × 0.8 mm air bore. The walls end
at the matched port planes, x = 2 mm and 14 mm. Air separates each end
from its eight-cell domain PML by 1.2 mm. Each matched port has its own
absorber. The `2D port example <../matched_port_2d/README.rst>`_ shows
the same arrangement in a planar guide.

Each modal window extends two cells into the three-cell walls. This
keeps the physical copper boundary inside the port's artificial PEC rim
and leaves a cell of opaque metal beyond the rim. Ending the window at
the air–metal boundary would impose PEC there and remove the wall loss.

The automatic pulse uses a 32 GHz transition on either side of the
measurement band to keep significant excitation between the first two
guide cutoffs near 94 and 187 GHz. The smooth copper preset models a
thick nonmagnetic conductor at 293 K. Its 80–200 GHz fit covers the
pulse and the modal anchors.

Material syntax
---------------

A metal preset requires a fit range in Hz. With ``fit_order="auto"``,
the fitter tries increasing pole counts until the fit meets the
requested tolerance. A geometry-only run always writes the fit plot.
Set ``plot_fit=True`` to keep the plot during a full FDTD run as well.

The following fragment uses the lower y wall from ``run_comparison.py``.
It assumes an existing ``scene`` and ``import gprMax``.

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
        p1=(0.002, 0.0003, 0.0003),
        p2=(0.014, 0.0006, 0.0017),
        material_id='copper_wall',
        averaging='n',
    ))

The corresponding hash commands for the material and one wall are

.. code-block:: text

    #surface_impedance: copper_wall preset copper 80e9 200e9 auto 2e-3 y
    #box: 0.002 0.0003 0.0003 0.014 0.0006 0.0017 copper_wall n
