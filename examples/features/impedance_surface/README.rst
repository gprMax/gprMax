Surface-impedance examples
==========================

Use a surface-impedance boundary condition (SIBC) to model a conductor
without resolving the fields inside the metal.

First copper model
------------------

The `copper block <copper_block.py>`_ fits a copper surface, assigns
it to a box and records the reflected pulse. With gprMax installed,
run this command from the directory containing ``examples/``.

.. code-block:: console

   python examples/features/impedance_surface/copper_block.py

Open ``cu.h5`` in the working directory. The electric field is at
``rxs/rx1/Ez`` in V/m. The fitted model is at
``surface_impedance_models/model1``.

Compare fields and wall losses
------------------------------

Each case below includes a model, plotting script and reference figure.

* `Buried copper cylinder <copper_cylinder_2d/README.rst>`_
  compares two polarizations of a 1 GHz pulse above conductive soil.
* `Matched 2D port <matched_port_2d/README.rst>`_
  compares broadband transmission through four types of impedance wall.
* `Rectangular waveguide <rectangular_waveguide_comparison/README.rst>`_
  compares copper loss measured between matched ports with the attenuation
  predicted by the complex modal index. A PEC run provides the reference.

Both waveguides use ``matched=True`` at the wall ends, just as for a PEC
guide. gprMax builds the guide extensions and their absorbers automatically.

The models default to the CPU. The buried cylinder and matched 2D port
also accept ``--gpu 0`` for CUDA or ``--metal`` for single-precision Apple
Metal. Keep device comparisons in separate ``--output-dir`` directories.
