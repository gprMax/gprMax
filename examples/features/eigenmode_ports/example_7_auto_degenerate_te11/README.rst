7. Resolve the two TE11 polarizations
=====================================

A circular waveguide supports a pair of TE11 modes with the same
propagation constant. The tracker finds the pair automatically and
orients it along global x and y. Both matched ports monitor both
polarizations over 20–24 GHz. The solver selects the initial anchors
from the band and the pulse spectrum, then checks the interpolation
at interval midpoints.

The PEC block and its air bore span z = 24–64 mm. The two matched
ports sit on those end faces. Air separates the block from the
eight-cell domain PMLs by 16 mm on the input side and 8 mm on the
output side. Each port has its own auxiliary guide and absorber.

With gprMax installed, run from the directory containing ``examples/``.
These output stems put new results in your working directory and keep
the recorded plots below intact.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --geometry-only --output te11_preview
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --mode 1 --output te11_x
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.plot_results --mode 1 --input te11_x
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --mode 2 --output te11_y
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.plot_results --mode 2 --input te11_y

Inspect the preview fields and dispersion first. Then compare
``te11_x_results.png`` and ``te11_y_results.png``. Transmission should
remain in the launched polarization. Each port started with six
automatic anchors and added eight during refinement. Both recorded
double-precision CPU runs gave a peak co-polarized S11 of −75.87 dB,
with all 41 bins valid for power waves. See the
`x launch <auto_degenerate_te11_mode1_results.png>`_,
`y launch <auto_degenerate_te11_mode2_results.png>`_ and
`recorded measurements <recorded_results.json>`_.

Changing the model
------------------

* Set ``mode_polarizations="y"`` for y and −x. With ``modes=(1,)`` the
  tracker still solves for the partner internally, but only reports mode 1.
* The air bore is carved after the PEC volume. With ``averaging="y"``
  PEC wins at shared wall samples. With ``averaging="n"`` air wins at
  samples touched by the bore. This can change the effective bore size
  and cutoff. Both solvers read the same final material assignments.
* The model uses the default ``verification="fast"`` and sets
  ``plot_fields=True`` for inspection. The equivalent
  `hash input <auto_degenerate_te11.in>`_ launches mode 1.
