.. _dgtd-coherent-drives:

Driving several modes
^^^^^^^^^^^^^^^^^^^^^

A port can launch several of its measured modes at the same time. Declare
one excitation per distinct ``(port, mode)`` pair. For example, to drive
two propagating modes already declared on port 1 in quadrature, use

.. code-block:: python

   region.add(g.EigenmodeExcitation(port=1, mode=1, power=0.5))
   region.add(g.EigenmodeExcitation(port=1, mode=2, power=0.5,
                                    phase_deg=90, plot_waveform=True))

Use a shared waveform ID or leave all drives on ``"auto"``. At positive
frequencies, a drive scales its own sheet by
:math:`A\exp(i\phi-2\pi i f\tau)`, with :math:`A` from ``amplitude`` or
the square root of ``power``, phase from ``phase_deg`` and delay from
``delay_s``. A delay changes the phase slope across a band. Choose the
time window to contain the delayed signal and its response. The padded
inverse transform discards samples outside that window. A requested PNG
shows the individual drive and its DFT. For simultaneous drives, filenames
include both the port and mode numbers.

Read the arrays under ``eigenmode_ports/portN``. Each row corresponds to a
requested mode and each column to a frequency.

* For one isolated incident channel :math:`j`, ``S`` contains
  :math:`b_i/a_j` for every measured channel :math:`i`. The same values
  and validity flags are in ``<output>_sparameters.csv``.
* For simultaneous drives, ``active_S`` contains :math:`b_i/a_i` on
  each excited channel. ``active_S_driven`` marks those rows. Undriven
  rows contain NaN. See also ``<output>_active_sparameters.csv``. Separate
  single-drive cases are needed to identify all columns of a network.
* Inspect ``coefficient_valid_S`` or ``coefficient_valid_active_S`` before
  using a ratio. Restrict power comparisons to ``power_wave_valid_S`` or
  ``power_wave_valid_active_S``. The raw complex ``incident`` and
  ``outgoing`` spectra remain available on every channel.

.. _dgtd-open-verification:

Checking modal convergence and open guides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``EigenmodePort(..., verification="full")`` to repeat each modal
solve after bisecting each line segment or splitting each triangle into
four mapped children. The solver checks the original fields against the
refined basis using the physical mass matrix. For repeated roots the
check compares the subspaces. This verification leaves the time-domain
mesh and the launched profiles unchanged.

For a bound mode of an open dielectric guide, choose an interior aperture
across the guide and set ``open_aperture=True``. The solver checks the
finite window with temporary PEC truncation in the modal problem. It
also solves on two concentric windows of 1.25 and 1.5 times the width
in each transverse direction. Keep the largest window outside the PML
and inside the domain. Native CAD inserts the cuts. An imported mesh
must already have conforming partitions. The volume mesh has no wall
on the artificial rim. Supply a suitable domain termination and, if
needed, a separate ``launch_offset``. Omit ``pml_backing`` and
``VirtualWaveguide``. This procedure tests transverse confinement of
bound modes. It cannot recover radiation continua or leaky resonances.

In the simulation or mode-field file, ``verification/passed`` is ordered by
frequency and then requested mode. Inspect ``mesh_overlap``,
``mesh_beta_drift`` and the corresponding ``padding_25_`` and
``padding_50_`` datasets for failed checks. Drift is
:math:`|\Delta\beta|/\max(|\beta|, k_0)`. Edge fractions measure the
largest fraction of electric or magnetic squared norm on the outermost
elements. Adjust ``verification_overlap``, ``beta_drift_tolerance`` and
``edge_fraction_max`` via ``tracking_config``. Failed checks clear the
power validity mask. Verification solves count towards ``max_solves``.
