Surface-impedance examples
==========================

Use a surface-impedance boundary condition (SIBC) to model a conductor
without resolving the fields inside the metal. Start with the buried
cylinder for an A-scan, or choose a guide to examine the wave at a port.
Each case includes a model, plotting script and a reference figure.

* `Buried copper cylinder <copper_cylinder_2d/README.rst>`_
  compares two polarizations of a 1 GHz pulse above conductive soil.
* `Matched 2D port <matched_port_2d/README.rst>`_
  compares broadband transmission through four types of impedance wall.
* `Rectangular waveguide <rectangular_waveguide_comparison/README.rst>`_
  compares copper loss measured between matched ports with the attenuation
  predicted by the complex modal index. A PEC run provides the reference.

Both waveguides use ``matched=True`` at the wall ends, just as for a PEC
guide. gprMax builds the guide extensions and their absorbers automatically.

Run the commands from the directory containing ``examples/`` with gprMax
installed. The models default to the CPU. Both 2D models also accept
``--gpu 0`` for CUDA or ``--metal`` for
single-precision Apple Metal. Keep device comparisons in separate
``--output-dir`` directories.
