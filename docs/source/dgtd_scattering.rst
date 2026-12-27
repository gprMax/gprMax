*************************************
Plane waves, absorbers and far fields
*************************************

For radar cross section, enclose the target in an injection box and
sample the scattered field outside it. For radiation from a driven
antenna, enclose the feed and conductors in the measurement surface.
In both cases leave space for an absorber beyond the surface.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-scattered-plane-wave:

Plane-wave excitation for scattering
====================================

Place a total-field/scattered-field (TF/SF) box around the object to
illuminate it from a prescribed direction. Inside the box, the solver
advances the total electric and magnetic fields. Outside, it advances the
scattered fields. A closed NTFF surface outside the six injection faces
therefore measures scattering directly. This example illuminates a target
centred at (81, 81, 81) mm and records its bistatic radar cross section
(RCS) at two frequencies. Use a larger domain that leaves room outside
the NTFF surface for the absorbing layer.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   region.add(g.DiscretePlaneWaveAngles(
       p1=(0.045,) * 3, p2=(0.117,) * 3, theta=70, phi=35, psi=90,
       waveform_id="pulse"))
   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.132,) * 3, id="scatter"))
   region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band",
                                        frequencies=[3e9, 4e9]))
   region.add(g.NTFFFarField(transform_id="band", id="cut", theta=[40, 70, 100],
                             phi=[35, 35, 35], outputs=["rcs", "Etheta", "Ephi"]))

The incident electric field follows the selected waveform at the upstream
corner of the box. For a uniform lossless medium the solver delays that
waveform at each surface point by the propagation time. Keep both sides
of each injection face in the same local material and clear of the PML.
For the axial illumination of layered soils and lossy or dispersive
materials on CPU and CUDA see :doc:`dgtd_terrain`. For RCS use a uniform
lossless isotropic background. Scatterers can use the DG volume and wall materials
described in :doc:`dgtd_antenna`. When building native geometry, Gmsh inserts the six
rectangles before meshing. An imported mesh must already resolve them as
interior triangle faces. The uniform lossless TF/SF source works with every
time integrator available on its region on CPU, CUDA and Metal.
The output ``ntff/scatter/frequency/band/far_field/cut/fields/rcs`` is
in square metres. Its normalization uses the incident spectrum evaluated
at the centre of the TF/SF box with the same window as the surface fields.
Use one plane-wave excitation per RCS run. The closed NTFF box must strictly
enclose the physical scatterers, including conducting sheets and the faces
of excluded PEC, PMC and impedance solids. Keep its integration elements
clear of the domain absorber and any port backing PML.

Read the Boolean array ``rcs_valid`` in the transform group before plotting.
The default incident spectral power floor is −40 dB relative to the peak
over the sampled source record. Set ``rcs_incident_floor_db`` on
``NTFFFrequencyTransform`` or ``KSIRFrequencyTransform`` to override the
``DGTDSolver`` value for one transform. For example, use
``rcs_incident_floor_db=-30`` to accept incident power at or above 0.1%
of the peak. A request for a single weak frequency uses
the same full-band reference. Invalid RCS values are NaN. The transform
also records ``incident_relative_power_db``. Each RCS far-field group holds
``rcs_co`` and ``rcs_cross`` in square metres. The co-polar axis is the
incident electric polarization projected into the observation plane. Along
the incident electric axis, the incident magnetic polarization fixes the
cross-polar axis. The two components sum to total RCS.

The incident mask measures illumination bandwidth. To measure numerical
scattering at a deep null, repeat the run with the target replaced by the
background material and compare both polarizations at the same angles.
The sphere driver accepts ``--empty`` and records the maximum residual RCS
in each cut pair for every valid frequency.

The PEC sphere driver uses an axial wave travelling along +x with electric
polarization along +z. Its 40 mm TF/SF box encloses the 32 mm diameter
sphere. A concentric 42 mm NTFF box records the scattered field for
comparison with :ref:`Mie theory <dgtd-mie-reference>`.

.. _dgtd-sphere-orders:

Comparing field and geometry orders
-----------------------------------

From the repository root, the following command runs P2 fields on
quadratic geometry with an 8 mm bulk mesh cap and writes
``runs/pec_sphere/dg_p2_8mm.h5``. Pass ``--geometry-order 1`` with a new
``--output`` directory for a straight-sided control. To vary only the field
order, keep ``--geometry-order`` fixed for both runs.
The :download:`DGTD sphere driver <../../examples/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../examples/dgtd/pec_sphere/sampling.py>`
defines both observation planes and reads the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python examples/dgtd/pec_sphere/run_dgtd.py --size-mm 8 --gpu 0

The order study in ``testing/dgtd/pec_sphere`` starts from the coarse mesh
preset and runs P1 through P4. Each run uses the default refinement pilot
and LTS-AB3 with up to four levels. Add ``--linear-controls`` for Q1 controls
and ``--no-refinement`` to hold the corner mesh fixed. Use a fresh output
directory for each study and omit ``--gpu 0`` for OpenMP.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
   python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders --output runs/pec_sphere/figures

Check ``manifest.json`` for completed cases, field and geometry orders,
the number of curved cells, local step counts, solve time and RCS error
against Mie theory. The companion study in ``testing/dgtd/subgrid_pec_sphere``
compares the same geometry choices in a Yee host.

.. figure:: ../../testing/dgtd/pec_sphere/figures/orders.png
   :alt: Angular RCS errors and local step populations for field orders one through four

   Standalone sphere with LTS-AB3. The band RMS error fell from 5.479% at
   P1/Q1 to 0.296% at P2/Q2. On the same 7,094-element cubic mesh, P3/Q3
   gave 0.152% and P4/Q3 gave 0.054%. The right panel counts tetrahedra
   at each occupied step size.

Absorbing boundaries
====================

The next declaration sets the outer boundary of the radiation problem.
Add ``PMLThickness`` to the standalone domain to place a **perfectly
matched layer** (PML) around its exterior. Outgoing waves lose amplitude
as they cross the layer. Its thickness is part of the box dimensions
specified by ``DGTDDomain``.

The exterior PML occupies the outer 9 mm of the mesh on all six sides. A
six-entry ``thickness_m`` specifies different depths in the order
:math:`x_-,y_-,z_-,x_+,y_+,z_+`. The first example uses a 60 mm box, so a
9 mm layer leaves a physical region extending 21 mm on each side of the
antenna origin.

.. code-block:: python

   domain.add(g.PMLThickness(thickness_m=0.009))

To give the top layer a depth of 12 mm in a different model, replace the
scalar with ``(0.009, 0.009, 0.009, 0.009, 0.009, 0.012)`` and check the
clearance from the sampling surface. Specifying metres keeps the absorber
depth fixed when refining the mesh. A matched port has its own absorber in
the auxiliary guide.

.. include:: dgtd_pml.inc

Far field
=========

Before meshing, add an ``NTFFSurface`` around the monopole to record
the fields needed for its radiation pattern. During the run, the
near-to-far-field (NTFF) transform samples electric and magnetic fields
on this closed surface. From those samples it computes the far field at
the requested frequencies and angles.

Place the closed ``NTFFSurface`` in a homogeneous, lossless region between
the antenna and the exterior absorber. Put every active point source
strictly inside the box, including driven network terminals. Check
the full source path when scanning. A source on the box is ambiguous.
The monopole's box has a half-width
of 18 mm, leaving 3 mm to the inner PML edge. The example inserts a vacuum
box of half-width 20 mm before adding the conductors. This partitions the
mesh so that a tetrahedron crossing the observation surface cannot also
extend into the absorber.
``NTFFFrequencyTransform`` samples the surface fields. ``NTFFFarField``
specifies angular cuts and field components. Here :math:`\phi=0^\circ` and
:math:`\theta` runs from the positive to the negative antenna axis.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :pyobject: add_radiation_cut

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

The CUDA and Metal recorders accumulate up to 64 frequencies per kernel
launch. For each frequency, they track six field components at every node
of each tetrahedron cut by the surface. CUDA uses a complex double for
each sum. Metal uses two complex single-precision values, one for the sum
and one to compensate for rounding error. At P2 the accumulators take
960 bytes per intersected tetrahedron per frequency on either GPU.
Additional angular cuts using the same transform share this storage.
