*****************
Lumped excitation
*****************

Use a lumped feed when a single voltage and current describe the
connection. The gap selects the part of the mesh that carries current.
The circuit specifies the relation between voltage and current there.
For the amplitude of a propagating mode on a cross section, use
:doc:`DGTD_eigenmode`.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-feeds:

Choosing a circuit
==================

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Circuit
     - What the waveform specifies
     - What sets the load
   * - :ref:`dgtd-voltage-feed`
     - Open-circuit generator voltage
     - Series resistance, or zero for a prescribed gap voltage
   * - :ref:`dgtd-line-feed`
     - Incident voltage wave
     - Characteristic impedance of the line
   * - :ref:`dgtd-network-feed`
     - Generator voltage, if driven
     - Admittance of the connected network

In 3D, all three circuits accept the same gap definition. In 2D, use
a :ref:`voltage source <dgtd-voltage-2d>`. A
:ref:`magnetic frill <dgtd-frill>` has its own annular aperture on a PEC wall.

To use CUDA, pass ``gpu=[0]`` to ``g.run`` for either a standalone domain
or a DGTD subgrid. Use the same gap and circuit definitions as on the CPU.
The CPU identifies the gap in the mesh and builds the weights for measuring
voltage and applying current. During time stepping, the GPU applies those
weights, advances the network state and records the terminal traces.

.. _dgtd-terminal-geometry:

Defining the gap
================

Suppose two conductors face each other along z. The vacuum between
them already has the tag ``feed_gap``. Set ``region`` to the
``DGTDDomain`` or ``SubGridDGTD`` containing both contacts. Define
the waveform and select the existing gap once.

.. code-block:: python

   gap = dict(gap="feed_gap", polarisation="z")
   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=4.5e9))

Choose **one** of the three circuit snippets below. Each uses the
same ``gap`` and ``pulse``. To change the geometry, replace the gap
selection and leave the circuit unchanged.

.. _dgtd-volume-gap:

Volume gap
----------

Use the tag of a ``Box`` or ``Cylinder``, or the name of a physical
volume in an imported mesh. If the model has no such region, define
it once when building the geometry. This example uses a cylinder.

.. code-block:: python

   region.add(g.Cylinder(p1=(0.040, 0.040, 0.030),
                         p2=(0.040, 0.040, 0.032),
                         r=0.001, tag="feed_gap", material_id="free_space"))
   gap = dict(gap="feed_gap", polarisation="z")

Fit the two end faces to the conductors. Preserve the gap material and
avoid cutting away metal. Keep the whole feed clear of the subgrid
boundary. For the 2D extrusion convention see :ref:`dgtd-voltage-2d`.

The same weighting sets the drive current and the measured voltage.
See :ref:`dgtd-volume-theory` for the power identity and charge balance.

For a tagged axial ``Cylinder`` with **linear** native DGTD geometry,
the mesher extrudes one inscribed polygon with ``curvature_points``
sides. This keeps side facets parallel to the current. A cylinder with
independently triangulated rings can have tilted side facets. Curved
native geometry and imported meshes retain their own geometry maps.
Hold the physical cross section fixed while refining the surrounding
mesh. Then check the circle resolution separately.

For this gap DGTD computes :math:`V=-L\langle E_z\rangle` from the length
:math:`L` along the polarization axis and the volume average of the field.
The name selects the entire physical group. The polarisation selects
the direction across it. If you also supply ``p1`` or ``p2``, DGTD issues
one warning naming the ignored endpoints and uses the named group.
An empty or unknown name is an error. A named volume keeps the feed
cross section fixed during refinement.
The output ``Position`` is the centroid of the selected region.

.. _dgtd-sheet-gap:

Sheet gap
---------

Use a :ref:`tagged Plate <dgtd-args-sheet>` for a rectangular sheet.
Omit ``material_id``. Use a tag distinct from every volume group, including
groups in an imported mesh. Give each sheet its own rectangle, clear
of other fitted surfaces. Both sides must have the same lossless isotropic
material. The current flows in the plane of the plate along the selected
axis. A sheet in the xz plane can therefore carry a z-directed current.

.. code-block:: python

   region.add(g.Plate(p1=(0.039, 0.040, 0.030),
                      p2=(0.041, 0.040, 0.032), tag="feed_gap"))
   gap = dict(gap="feed_gap", polarisation="z")

Keep both sides of the sheet inside the region. On an imported mesh,
the sheet must coincide with interior triangles. In a subgrid the
:ref:`central trace <dgtd-sheet-theory>` supplies the sheet voltage.

.. _dgtd-feed-physics:

Finite-radius line
------------------

Two endpoints specify a path. The radius specifies the cross section
carrying current. If no volume or sheet represents the contact, supply
the endpoints and radius in metres. This example connects the centres
of two faces 2 mm apart.

.. code-block:: python

   gap = dict(p1=(0.040, 0.040, 0.030), p2=(0.040, 0.040, 0.032),
              radius=0.5e-3)

The endpoints must differ along exactly one coordinate axis. DGTD infers
``polarisation`` and checks any value you supply. Reversing the
endpoints reverses the voltage and current references.

With just ``p1`` and ``polarisation``, DGTD centres the line on ``p1``.
The line points along the positive coordinate axis. Its length is **one
tenth of the free-space wavelength** at the design frequency, or
9.993 mm at 3 GHz. This placement requires a design frequency.

Omitting ``radius`` selects ``radius="auto"`` for both placements.
The starting radius is one hundredth of the free-space wavelength at
the design frequency. DGTD limits it to one quarter of the available
radial clearance at recognised contacts, domain walls and neighbouring
parallel feeds. An explicit ``DGTDMesh(max_frequency=...)`` sets the
design frequency. Otherwise DGTD uses the source band, normally four
times the carrier frequency for a standard waveform. A two-point
terminal without a band starts at one sixteenth of its length.
Changing a probe, DFT bin, mesh preset or pilot resolution leaves the
physical dimensions fixed.

.. warning::

   DGTD reports the radius used to regularise every 3D line port.
   The input impedance depends on this radius. To resolve the field
   inside a known contact, specify its physical volume using
   ``gap`` and ``polarisation``. Omit ``radius`` for a named gap.

DGTD projects the current onto the existing tetrahedra. It adds no
wire or feed solid to the CAD. Between suitable flat PEC contacts it
uses a wider numerical support and a passive circuit to recover the
terminal voltage. A direct disk projection applies at open ends.
Reserve room for the complete support within the region. See
:ref:`dgtd-line-theory` for the assumptions and limits of this model.
Use a named gap for a heterogeneous contact or when you need the local
fields inside the physical feed.

Small feeds can require fine elements and higher local field orders.
For standalone DGTD, use ``lts-ab3`` to reduce the impact on the global
step. For a DGTD subgrid, use ``lts-verlet`` to limit the extra work per
Yee step. These are the respective automatic choices. Both allow up to
four time levels. See :ref:`dgtd-feed-resolution` for the effect of
radius and order on accuracy and time steps.

.. _dgtd-voltage-feed:

Voltage source
==============

Use ``VoltageSource`` when the specified waveform is the generator’s
open-circuit voltage :math:`V_g`. With a positive series resistance
:math:`R`, the current into the antenna is :math:`I=(V_g-V)/R`.

.. code-block:: python

   region.add(g.VoltageSource(**gap, resistance=50, waveform_id="pulse", id="feed"))

A 1 V generator with 50 Ω series resistance delivers 0.5 V to a matched
50 Ω load. Set ``resistance=0`` to impose the gap voltage during the
drive interval. In that case ``reference_impedance`` sets the reporting
reference for :math:`S_{11}` and defaults to 50 Ω. A resistive source
uses its series resistance. In standalone DGTD the upwind sheet flux
requires positive series resistance if you set ``start`` and ``stop``.
For a prescribed voltage over a finite interval, use a volume gap.

.. _dgtd-line-feed:

Transmission-line port
======================

Use ``TransmissionLine`` to connect a matched, semi-infinite line
directly to the gap. The waveform gives the incident voltage
:math:`V^+` at the gap. The positive ``resistance`` sets the
characteristic impedance :math:`Z_0` in ohms.

.. code-block:: python

   region.add(g.TransmissionLine(**gap, resistance=50, waveform_id="pulse"))

The reflected voltage is :math:`V^-=V-V^+`. The current into the antenna
is :math:`I=(2V^+-V)/Z_0`. For example, a matched 50 Ω load returns no
wave, so the gap voltage equals the incident pulse.

To match this line with a ``VoltageSource``, use :math:`R=Z_0` and
double the waveform amplitude. A 0.5 V incident wave on a 50 Ω line
then gives the same drive as the 1 V generator above.

.. _dgtd-network-feed:

Network terminal
================

Use ``NetworkTerminal`` for a frequency-dependent feed or load. In this
example the antenna sees a 50 Ω resistor in parallel with a 1 pF
capacitor. ``RationalNetwork`` defines the admittance and
``NetworkTerminal`` connects it to the gap.

.. code-block:: python

   region.add(g.RationalNetwork(id="rc", conductance=1 / 50, capacitance=1e-12))
   region.add(g.NetworkTerminal(**gap, network_id="rc", id="feed"))
   region.add(g.NetworkExcitation(terminal_id="feed", waveform_id="pulse"))
   region.add(g.NetworkPort(terminal_id="feed", reference_impedance=50))

Omit ``NetworkExcitation`` to leave a passive termination on a second
feed. Include ``NetworkPort`` to record voltage, current and spectra
under ``ports/feed``. Its ``reference_impedance`` sets the reporting
reference. The resistor and capacitor in ``RationalNetwork`` determine
the physical load. ``Inetwork`` is positive into the circuit. The solver
uses the opposite current direction for ``Zin`` and the wave amplitudes
at the antenna. Check ``valid_S11`` before plotting reflection.

For a capacitive network, keep the generator voltage continuous at
the start and end of the drive window. The circuit uses the waveform
derivative during that interval.

.. _dgtd-voltage-2d:

Voltage sources in two dimensions
=================================

Use ``VoltageSource`` with an active electric component. In this TMz
example, ``domain`` is the planar region and z is the invariant axis.

.. code-block:: python

    from math import inf

    domain.add(g.VoltageSource((0.02, 0.02, inf), "z", 50, "pulse", id="feed"))

The default gap is the containing triangle. With ``gap="feed_gap"`` and
``polarisation``, DGTD uses the entire tagged planar region and ignores
both points. In either case the voltage is minus the area-averaged axial
field times the gap length. For TE the length is the extent along the
polarisation axis. An in-plane TE feed can also use ``p1`` and ``p2`` for
a directed line integral. A TM feed uses a one-metre extrusion along
the invariant axis, so omit ``p2``. All terminal currents and powers
refer to that extrusion. DGTD warns for point and line feeds because
their effective width can change with mesh refinement. Use a named
area to keep the feed geometry fixed in the plane.

A positive resistance gives a Thevenin source with exact exponential
relaxation at each half step. Zero resistance constrains the voltage.
Inspect ``ports/feed`` or ``dgtd/ports/feed`` for a DGTD subgrid. For hard
sources, read ``time_current`` for the reaction-current times. The coupled
hard-current trace uses the first fine electric midpoint of each host interval.

.. _dgtd-subgrid-terminal:

Terminals inside a subgrid
==========================

Add the conductors, gap and drive to the same ``SubGridDGTD`` using
global coordinates. Keep the entire current distribution clear of
the coupling boundary. For a finite-radius line, check the numerical
support as well as the physical radius.

For example, place a 500 Ω voltage source at ``feed_point`` in a
dispersive medium. In this example the point selects a line centred
on the feed. The solver determines its length from the design frequency.

.. code-block:: python

   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   region.add(g.VoltageSource(p1=feed_point, polarisation="z",
                              resistance=500, waveform_id="pulse", id="feed"))

For a transmission line between contacts 4 mm apart, replace the
voltage source with the following declaration. Set the incident
waveform amplitude to half the open-circuit generator voltage.

.. code-block:: python

   x, y, z = feed_point
   region.add(g.TransmissionLine(p1=(x, y, z - 0.002),
                                 p2=(x, y, z + 0.002), radius=0.0004,
                                 resistance=500, waveform_id="pulse"))

The coupled mesh pilot preserves the physical feed dimensions. Both
Verlet methods advance the series compensation with the load. The
solver updates the current, conductivity and polarisation together at
the electric midpoint. A hard source imposes the voltage at each active
fine-step endpoint. The solver records voltage and current on the host
clock, including the final sample for the 3D terminal. Both subgrid
methods default to P2 and a DG Courant factor of 0.75.

.. _dgtd-frill:

Magnetic frill on a PEC wall
============================

For a monopole extending from a PEC plane in the positive axial direction,
use ``MagneticFrillSource`` on a standalone 3D domain with RK4, AB3 or LTS-AB3.
The following feed sits on the bottom face at z = 0, in air.

.. code-block:: python

   base = (0.015, 0.015, 0)
   region.add(g.ThinWire(p1=base, p2=(0.015, 0.015, 0.016), radius=0.002))
   region.add(g.MagneticFrillSource(
       p1=base, polarisation="z", waveform_id="pulse", zcoax=50
   ))

The wire or axial PEC cylinder sets inner radius :math:`a`. The model
assumes the coax has the same uniform lossless dielectric as the aperture.
It uses :math:`b = a \exp(2\pi Z_0 / \eta)` for the outer radius, where
:math:`\eta` is the intrinsic impedance of that dielectric. The whole
annulus must lie on the fitted PEC wall. The magnetic load uses the
azimuthal field to measure current, with voltage :math:`2 V^+ - Z_0 I`.
Each wall triangle sampled by the aperture uses a centred PEC flux.
The drive itself covers only the annulus. Refine the antenna mesh to
check convergence of the feed current.
Inspect ``frills/frill1`` for both radii, the line traces and S11.
Use ``frill1`` as the port ID for power normalisation.

.. _dgtd-terminal-output:

Voltage, current, impedance and reflection
==========================================

Read the following paths from the file root for standalone DGTD.
For a single subgrid, prefix each path with ``/dgtd/``. For several
subgrids use ``/dgtd/<id>/``.

* The voltage source above writes ``Vgenerator``, ``Vtotal``, ``Itotal``,
  ``Zin`` and ``S11`` under ``ports/feed``. Use ``time_current`` for
  the reaction current of a hard source if the final voltage sample
  has no corresponding current sample.
* The network writes its measurements under ``ports/feed`` when you
  add ``NetworkPort``. Check the sign of ``Inetwork`` before comparing
  it with current into the antenna.
* The first transmission line writes ``Vinc``, ``Iinc``, ``Vtotal``
  and ``Itotal`` under ``tls/tl1``.

Use ``valid_S11`` to select frequencies with sufficient incident signal
and a defined reflection coefficient. Read the line spectrum from an open
standalone HDF5 file ``out``.

.. code-block:: python

   line = out["tls/tl1"]
   valid = line["valid_S11"][:].astype(bool)
   frequency = line["frequency"][:][valid]
   s11 = line["S11"][:][valid]

For a subgrid, use ``out["dgtd/tls/tl1"]``. Inspect ``source_valid``
to check the drive strength and ``mesh_valid`` to assess spatial resolution.

A short pulse can fall entirely between two output samples. For a gated
drive or a solver that takes several steps per output interval, read
``Vgenerator_applied`` to see what the solver applied. Transmission
lines, magnetic frills, finite-resistance voltage sources and driven
networks with a ``NetworkPort`` record this history in volts. Each
entry gives the mean drive over one integration step. A planar
resistance uses a half-step.
The dataset's ``SampleInterval`` and ``TimeSampleOffset`` locate each
entry at the interval midpoint. The transform includes only intervals
completed by the final output sample.

``Vgenerator`` and ``Vinc`` retain their instantaneous output samples.
When ``GeneratorSpectrumSampling="interval_mean"``, the solver uses
the applied drive and the measured terminal response to calculate the
spectra. The convergence monitor and antenna power calculation use
the same convention.

For a 3D hard voltage source driven by an impulse or a user function,
the prescribed part of the reaction current depends on the change in
voltage since the preceding output sample. The initial clamp sets the
reference voltage. A 1 pF gap discharging by 1 V in 1 ps contributes
−1 A over that step, or −0.125 A averaged over an 8 ps output interval.
A rise and fall within one interval can cancel. Use a shorter output
interval to resolve both transitions.

DGTD retains every non-negative FFT bin. By default, it warns when a
frequency in the excited band has fewer than ten polynomial intervals
per shortest material wavelength. The warning leaves S-parameters,
impedance and gain available. Compare results on a finer mesh before
drawing conclusions at these frequencies.

Set ``spectrum_limit`` to change the warning threshold. Use
``spectrum_limit="nyquist"`` to silence the warning while keeping the
default ``mesh_valid`` diagnostic in the terminal spectrum. Select
impedance and admittance with ``valid_Zin`` and ``valid_Yin``.
A passive network can have a measurable impedance without a driven
reflection coefficient.

Checking the resolved gap
-------------------------

For named 3D volumes and sheets, ``Position`` is the centroid. ``P1`` and
``P2`` project that point onto the lower and upper bounds along the
polarisation axis. Their separation is ``GapLength``. A volume records
``FeedModel="volume"``, ``FeedBounds`` and an effective ``FeedArea``
equal to the integrated mesh volume divided by ``GapLength``.

A sheet measures the electric flux trace along the current direction,
averaged over the width. Inspect ``GapSheetGroup``, ``FeedModel="sheet"``,
``FeedWidth``, ``FeedSheetArea``, ``FeedBounds``, ``FeedFlux`` and
``FeedFluxResistance``. The last value enters the numerical flux.
Use ``ReferenceImpedance`` for power waves.

For a line, the terminal records ``P1``, ``P2``, their midpoint as ``Position``,
``GapLength`` and the design frequency ``FeedFrequency`` when known.
For ``FeedModel="finite_radius"``, ``FeedRadius``, ``FeedRadiusAutomatic``
and ``FeedArea`` describe the physical current disk. ``FeedSupportRadius``
and ``FeedBounds`` describe the projection. ``FeedCompensation`` is
``"direct"`` or ``"foster"``. The latter includes ``FeedSeriesL``,
``FeedParallelL`` and ``FeedParallelC`` in SI units. These rules apply to
standalone 3D DGTD and DGTD subgrids. See :ref:`fdtd-volume-terminal` for
Yee feed options.

The :ref:`dipole example <dgtd-line-validation>` compares the line and
volume models at the same contacts. See :ref:`dgtd-terminal-theory` for
the voltage and current definitions.
