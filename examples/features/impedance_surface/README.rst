Surface-impedance examples
==========================

Use a surface-impedance boundary condition (SIBC) to model a conductor
without resolving the fields inside the metal. Start with the buried
cylinder for an A-scan, or choose a guide to examine the wave at a port.
Each case includes a model, plotting script and a reference figure.

* `Buried copper cylinder <copper_cylinder_2d/README.rst>`_
  compares two polarizations of a 1 GHz pulse above conductive soil.
* `Copper screen and oblique cylinder <screen_3d/README.rst>`_
  measures scattering in air and separates the two faces of a thin sheet.
* `Matched 2D port <matched_port_2d/README.rst>`_
  compares broadband transmission through four types of impedance wall.
  Set ``matched=True`` at the wall ends to attach the guides and their
  absorbing layers automatically.
* `Rectangular waveguide <rectangular_waveguide_comparison/README.rst>`_
  compares copper loss measured between matched ports with the attenuation
  predicted by the complex modal index. A PEC run provides the reference.
* `Contacts and symmetry <pec_pmc_contacts/README.rst>`_
  inspects a copper block touching PEC and PMC volumes.

Run the commands from the directory containing ``examples/`` with gprMax
installed. The models default to the CPU. The buried cylinder, screen
and matched port also accept ``--gpu 0`` for CUDA or ``--metal`` for
single-precision Apple Metal. Keep device comparisons in separate
``--output-dir`` directories.
