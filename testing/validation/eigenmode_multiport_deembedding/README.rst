Eigenmode multiport de-embedding
================================

This validation separates the post-processing identity from the numerical
FDTD problem.

The prescribed analytical case defines a frequency-dependent two-port
scattering matrix :math:`S`, a non-diagonal incident matrix :math:`A`, and
forms :math:`B=SA` exactly. The production conditioned solve recovers
:math:`S` with a maximum Frobenius-norm error of
:math:`2.81\times10^{-16}`. Dividing each run only by its nominal source wave
has an error of at least :math:`2.17\times10^{-2}` for this prescribed case.

.. figure:: analytical_matrix_deembedding.png
   :alt: Exact two-port matrix recovery using full and diagonal incident matrices
   :width: 100%

   Recovery error and :math:`B=SA` residual for a known two-port response with
   deliberately non-zero passive-port incident waves.

The end-to-end case is a uniform, lossless PEC rectangular guide with two
matched eigenmode ports. Its dominant-mode response is

.. math::

   S_{21}(f)=\exp[-j\beta(f)L], \qquad
   \beta(f)=\sqrt{(2\pi f/c)^2-(\pi/a)^2}.

The 17 measurement frequencies span 20--24 GHz. On each port the default
automatic tracker added 13 midpoint solves to the three requested anchors
at 16.9, 22 and 27 GHz. This refines the modal interpolation while preserving
the frequency grid of the measured S matrix.

With 0.5 mm cells the maximum error in linear transmission magnitude is
:math:`1.26\times10^{-5}`. The maximum circular phase error is 0.371 degrees
against the continuum solution and 0.0038 degrees against the discrete Yee
solution. The driver checks both errors, with limits of 1.5 and 0.02 degrees
respectively. The latter comparison uses the recorded time step and cell
sizes in the TE10 dispersion relation.

On the former 1 mm grid the Yee relation alone predicts 1.510 degrees of
lag at 24 GHz. With midpoint refinement disabled, a positive phase offset
of 0.287 degrees partially cancelled this lag. Enabling refinement reduced
the offset to 0.0035 degrees and exposed the grid error. Halving the cell
size keeps the bore, port spacing and termination lengths fixed and reduces
the continuum error by a factor of about four.

The maximum measured network residual is :math:`2.39\times10^{-16}` for the
full solve and :math:`2.24\times10^{-4}` for the diagonal approximation.
The largest passive-to-active incident-wave ratio is 0.000222 and the
maximum incident-matrix condition number is 1.00044.

.. figure:: rectangular_waveguide_deembedding.png
   :alt: Two-port gprMax de-embedding compared with analytical TE10 propagation
   :width: 100%

   TE10 transmission magnitude and phase, followed by the measured
   :math:`B=SA` residual. The transmission curves nearly coincide, while only the full
   incident matrix recovers the measured network to numerical precision.

Run from the repository root::

    python -m testing.validation.eigenmode_multiport_deembedding.validate_rectangular_waveguide

Use ``--reuse`` to regenerate the CSV, JSON, and plots from the ignored
aggregate and first-case HDF5 files. Rerun without this flag after changes
to the guide or tracking settings.
