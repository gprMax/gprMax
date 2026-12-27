.. _dgtd-radiation:

Time histories, finite-distance receivers and saved surfaces
------------------------------------------------------------

A tetrahedral domain or subgrid can place several radiation requests on
the same box. Keep it clear of sources, absorbing layers and walls. For
a homogeneous exterior, enclose every scatterer and material contrast.
For a layered exterior, the material on the box and outside it must follow
the declared stack. A face may cross layer interfaces but should never
lie along one.

In this example a source near the origin radiates into a homogeneous
background. Coordinates are global metres. The finite-distance receiver
can be beyond the simulation mesh.

.. code-block:: python

   domain.add(g.NTFFSurface((-0.02,) * 3, (0.02,) * 3, "box"))
   domain.add(g.NTFFTimeFarField(65, 0, "box", id="pulse"))
   domain.add(g.KSIRFrequencyTransform("box", "scan", [3e9, 4e9],
                                       save_surface_dft=True))
   domain.add(g.KSIRFrequencyRx((0.12, 0, 0), "scan", outputs=["Ez"]))
   domain.add(g.KSIRTimeRx((0.12, 0, 0), "box", outputs=["Ez"],
                            time_origin="first_arrival"))
   domain.add(g.KSIRFarField(65, 0, "scan", id="cut", outputs=["Etheta"]))

The Kirchhoff surface integral (KSIR) uses each DG field and its outward
normal derivative, including the geometric Jacobian for curved elements.
Place every receiver strictly outside a closed box. For points very close
to a face, check convergence under mesh refinement because the Green
function varies rapidly. Use ``KSIRFrequencyRxArray`` and
``KSIRTimeRxArray`` for Cartesian samples or ``KSIRFrequencyRxSpherical``
and ``KSIRTimeRxSpherical`` for radius and angles relative to the box
origin. Finite-distance outputs keep the physical spreading and delay.
``NTFFTimeFarField`` and its array variant report range-normalized
waveforms using the equivalent currents on the closed surface.

The fields share the DG output clock. Retarded-time observers gather the
elements cut by the box and deposit their contributions into time bins on
the CPU. This also applies to a CUDA field solve. Allow time for the pulse
to cross the box and for any internal reflections to decay. Check
``terminal_decay_ok`` in the output before interpreting the final samples.

Under ``ntff/box`` the example writes ``time_far_field/pulse``,
``time/rx1``, ``frequency/scan/receivers/rx1`` and
``frequency/scan/far_field/cut``. Each contains a ``fields`` group.
Time series use receiver or direction as the first dimension and time as
the second. Add each receiver's ``time_origins`` offset to ``times``
when using ``first_arrival``. Frequency results have shape
``(frequency, point)`` or ``(frequency, direction)``. Prefix paths
with ``dgtd/`` for a DG region coupled to a Yee host.

Layered radiation
^^^^^^^^^^^^^^^^^

Specify layers from the positive to the negative end of the chosen axis.
For an air region over a dielectric called ``soil``, a mesh interface at
``z=0`` and a box straddling the interface, use the following declarations.

.. code-block:: python

   domain.add(g.NTFFLayeredBackground("ground", "z", ["free_space", "soil"], [0.0]))
   domain.add(g.NTFFLayeredFrequencyTransform("box", "pattern", "ground", [3e9]))
   domain.add(g.NTFFFarField([20, 160], 0, "pattern",
                              outputs=["Etheta", "exterior_power", "exterior_maximum"]))
   domain.add(g.NTFFLayeredTimeTransform("box", "transient", "ground"))
   domain.add(g.NTFFLayeredTimeFarField(20, 0, "transient", id="up"))

Use positive frequencies, isotropic material IDs and lossless observation
half-spaces. Finite layers can include loss or dispersion in frequency
transforms. The direct time transform requires a lossless nondispersive
stack and propagating paths. Its ``impulse_tolerance`` and
``max_impulses`` bound the internal reflection calculation. Avoid exact
grazing directions. A single terminal ``"pec"`` can close either end of
the stack. Only a surface face coincident with that termination can be
omitted. Observe on the open side. Two-sided power, efficiency and maxima
require two open half-spaces. The ``exterior_regions`` summaries use
the total radiated power for directivity. RCS requires a homogeneous
incident background.

Reevaluating the angular grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``save_surface_dft=True``, choose new directions or a new phase
origin after a run. Frequencies are fixed by the saved transform.
For a coupled simulation with a single DG region, pass ``"dgtd/ntff/scan"``.
With multiple regions, include the region ID, for example
``"dgtd/right/ntff/scan"``. Older 3D DGTD files may need an explicit
``origin`` in metres.

.. code-block:: python

   result = g.evaluate_saved_surface_dft("run.h5", "scan", [15, 45], [0, 90])
   ez = result.range_normalized_fields["Ez"]  # two frequencies, four directions

The result contains Cartesian E and H for the Cartesian product of the
angles in degrees. A 3D equivalent-current, KSIR or layered transform uses
the range factor :math:`r\exp(+j k r)` with the observation wave number.
The 2D cylindrical transform uses :math:`\sqrt{r}\exp(+j k r)` and
requires directions in the active plane. The other features in this
section require a tetrahedral model.

Completing a symmetry-reduced box
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a standalone 3D model, declare each physical reflection plane on
the outer domain face. For instance, if the simulated region begins at
``x=0``, the following box represents an antenna with PMC symmetry.

.. code-block:: python

   domain.add(g.SymmetryBoundary(face="x0", type="pmc"))
   domain.add(g.NTFFSurface((0, -0.02, -0.02), (0.03, 0.02, 0.02), "half"))
   domain.add(g.NTFFFrequencyTransform("half", "full", [3e9]))

The symmetry face replaces the PML there. For imported meshes, label
the planar boundary with the same PEC or PMC condition. At most one
reflection plane per coordinate axis is allowed. Choose the source and
geometry for the required field parity. For a PEC reflection the normal
electric and tangential magnetic components are even. A PMC reflection
reverses those parities.

The solver automatically completes any NTFF box touching the declared
plane. Leave ``omit_faces`` empty. This example extends the effective box
to ``x=-0.03``, with its default origin at ``x=0``. Place finite-distance
receivers outside that completed box. Saved surface DFTs include all
images and the transform records ``symmetry_image_count``. A full-pattern
gain calculation counts a copy of each reduced-domain port in every image.
RCS normalization needs a full model. For a layered transform, use
reflection planes perpendicular to the material interfaces.
