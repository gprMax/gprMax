====================
Wire-dipole examples
====================

This directory keeps alternative feeds for the same 150 mm wire dipole close
together:

``antenna_wire_dipole_fs.in`` and ``antenna_wire_dipole_fs.py``
    Equivalent input methods for a 50 Ohm, one-cell resistive voltage source
    with an automatic terminal port. This is the recommended example. The HDF5
    ``/ports/feed`` group directly contains its frequency axis, corrected
    complex ``S11``, ``Zin``, and ``Yin``.

``antenna_wire_dipole_pattern.in`` and ``antenna_wire_dipole_pattern.py``
    Equivalent hash-command and Python API models. They add a closed NTFF
    surface and request full-sphere directivity, gain, realized gain,
    radiation efficiency, and total efficiency at 950 MHz.
    ``plot_wire_dipole_pattern.py`` reads those quantities directly from the
    HDF5 output.

``antenna_wire_dipole_transmission_line.py``
    Uses gprMax's one-dimensional transmission-line feed. It is retained for
    studies that need the explicit line voltage/current histories and the
    independent current-wave terminal check.

The two feeds are different numerical source models and should not be expected
to produce identical broadband terminal responses without a convergence and
reference-plane study.

Compare FDTD with standalone DGTD
---------------------------------

Run these commands from the repository root. Each case writes an HDF5 file
in ``runs/wire_dipole``. Omit ``--gpu 0`` to run on the CPU. The stored runs
used single-precision Yee fields (CPU for the line, CUDA for the other two
cases) and double-precision DGTD fields on CUDA.

.. code-block:: console

    example=examples/antennas/wire_dipole
    python "$example"/antenna_wire_dipole_dgtd.py --mesh yee --case tl
    for model in fs pattern; do
        python "$example"/antenna_wire_dipole_dgtd.py --mesh yee --case "$model" --gpu 0
    done
    for mesh in baseline graded; do
        for model in fs tl pattern; do
            python "$example"/antenna_wire_dipole_dgtd.py --mesh "$mesh" --case "$model" --gpu 0
        done
    done
    python "$example"/compare_wire_dipole.py --input-dir runs/wire_dipole

To redraw the figure from the committed ``results`` tables without rerunning
the simulations, run ``python examples/antennas/wire_dipole/compare_wire_dipole.py``.
The export checks the time windows and terminal validity masks before
writing ``fs.csv`` and ``tl.csv``. These contain the complex voltage-wave
reflection and input impedance at native frequency bins. ``pattern.csv``
contains all 2,664 directions per run, including the polar samples.
``summary.json`` records the actual sample intervals, pulse peaks, mesh
sizes, mean faceted wire areas, near-resonance bins, absolute gains and
efficiencies.

The ``fs`` and ``tl`` models use the original 50 × 50 × 200 mm domain.
``pattern`` uses 80 × 80 × 220 mm. All retain the 75 mm and 74 mm PEC arms,
1 mm feed, 10 mm outer PML and positive z-directed 1 GHz Gaussian pulse.
The formulations are HORIPML on the Yee mesh and Cartesian UPML in DGTD.
The DGTD model uses the 0.23 mm effective wire radius convention in
``testing/other_codes/matlab_mom/antenna_dipole_fs/README.md``.
The terminal samples the volume between the two wire faces. The Yee
voltage port applies its own discrete gap correction.

Two magnetic symmetry planes pass through the axis. The simulated quadrant
carries a quarter of the physical feed current at the full voltage. Its
200 Ω voltage-source resistance and 292 Ω line impedance correspond to
50 Ω and 73 Ω for the complete dipole. Divide the stored DGTD impedance by
four. The reflection coefficient is unchanged. The NTFF transform accounts
for the four images and their port power automatically.

The ``baseline`` mesh uses automatic Gmsh sizing with targets of
1.2–8 mm. The ``graded`` mesh uses ``graded_wire_mesh.py`` to fit twelve
facets around each conductor. Its radial rings have radii 0.23, 0.47, 1,
2.15, 4.7 and 9 mm. Beyond the last ring the vertices follow squares
fitted to the NTFF box where present and to the PML. Near the gap and the
arm tips the axial spacing is 1 mm, increasing to about 7.4 mm along
the arms. Splitting the extruded triangles into tetrahedra preserves the
wire cross section along both arms. The two meshes check sensitivity to
both the wire surface representation and the arrangement of elements.
