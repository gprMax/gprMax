===============
gprMax examples
===============

This directory is part of both source checkouts and binary wheel
installations. Wheel users can create a writable, version-matched copy with::

    python -m gprMax.examples copy

Run ``python -m gprMax.examples list`` to show the installed categories. The
copy command creates a versioned workspace containing this ``examples/``
directory, preserving the paths used throughout the documentation.

The examples are organised by application so that related hash-command input
files and Python API models can be found together.

``cad/``
    Build and measure parts, import a STEP assembly and voxelise a probe-fed
    antenna. Install ``gprMax[cad]`` to run these standalone Python scripts.

``gpr/``
    Ground-penetrating radar examples, divided into basic models, antenna
    models, materials, and subgridding applications.

``antennas/``
    General antenna examples that are not specific to GPR. This directory is
    organised by antenna family. The ``wire_dipole`` example keeps its
    transmission-line and voltage-port feeds together for comparison.

``dgtd/``
    Standalone triangular and tetrahedral models. Start with
    `an A-scan over a buried pipe <dgtd/buried_pipe/README.md>`_ or browse the
    `standalone cases <dgtd/README.md>`_. For CAD models, try the
    `bent-wire loop <dgtd/loop_antenna/README.md>`_ and the
    `microstrip-fed SIW slot <dgtd/siw_slot_antenna/README.md>`_.

``dgtd_subgrid/``
    Start with `two buried targets <dgtd_subgrid/buried_targets/README.md>`_
    to compare a DGTD subgrid with full DGTD and FDTD. The
    `subgrid cases <dgtd_subgrid/README.md>`_ include a buried pipe survey
    and scattering by a PEC sphere with the observation surface on the host grid.

``features/``
    Measure broadband transmission between
    `matched eigenmode ports <features/eigenmode_ports/README.rst>`_,
    follow `tracked modes <features/eigenmode_tracking/README.rst>`_ through
    a crossing or compare `surface impedance models <features/impedance_surface/README.rst>`_.
    This directory also includes plane waves and subgridding examples.

``jupyter-notebooks/``
    Interactive tutorials on 2D A-scans and B-scans, source waveforms and
    port measurements.

Equivalent text input and Python API versions of a model are stored in the
same directory wherever both are available. Keep full solver output, mesh previews and logs in a separate run
directory. Include a small figure or compact table when it helps a reader
recognise a successful run. Keep performance sweeps and convergence reports
in the source checkout under ``testing/``.

Radar cross-section examples
============================

To compare FDTD, DGTD and a DGTD subgrid against the Mie solution for
a perfectly conducting sphere, run this command from the workspace root::

    python examples/rcs/pec_sphere/compare_solvers.py

Add ``--gpu 0`` to use a CUDA device. The script creates a
``sphere-comparison/`` directory with the three HDF5 files, a plot and a
CSV of solve times, total run times and scattering errors.
