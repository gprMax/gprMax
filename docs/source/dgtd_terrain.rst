.. _dgtd-terrain:

Building soil, surface water and grass
======================================

A ground model has two parts. The **geometry** describes where the surface
and buried objects are. The **material law** describes how the electric
field responds in each part. The same shape filled with wetter soil can
produce a different travel time and a weaker echo because the material
stores and dissipates more electrical energy.

For a first model, start with a flat ``Box`` and one measured material.
Use a variable soil when the question involves changes in moisture,
surface texture or clutter. A random realization is a synthetic scenario.
A measured site needs measured parameters and a comparison against data.

Inspect a cross-section
-----------------------

Run the example from the repository root with the DGTD dependencies and
Matplotlib installed.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_ground --seed 42 --output ground

Open ``ground.png`` to see the actual triangle assignments written to
``ground.h5``. This short run illustrates the geometry. It has reflective
walls and a four-sample time window. For a radar trace, choose a pulse,
absorbing boundaries and a time window long enough for the return.

The example uses five material bins with volumetric water fractions of
7, 11, 15, 19 and 23 percent. These are the midpoints of equal intervals
spanning 5 to 25 percent. The Peplinski model converts texture, density and
moisture into the electrical parameters of each bin.

For this texture and density, the real part of the soil's relative
permittivity at 1 GHz rises from 6.01 in the driest bin to 16.20 in
the wettest. A pulse generally travels more slowly in the wetter
patches. The model also changes the conductivity and includes a
frequency-dependent response for water. The colours show which law
each element uses. They do not indicate the strength of a radar echo.

.. code-block:: python

   from math import inf
   import gprMax as g

   region = g.DGTDDomain((0, 0, 0), (0.40, 0.18, inf))
   region.add(g.DGTDMesh(max_frequency=1.3e9, max_size=0.006, terrain_intervals=32))
   region.add(g.SoilPeplinski(
       id="soil", sand_fraction=0.50, clay_fraction=0.20,
       bulk_density=1.5, sand_density=2.66,
       water_fraction_lower=0.05, water_fraction_upper=0.25,
   ))
   region.add(g.FractalBox(
       id="ground", p1=(0, 0, 0), p2=(0.40, 0.10, inf), mixing_model_id="soil",
       n_materials=5, frac_dim=1.5, weighting=(1, 1, 1), seed=42,
   ))

The material selection can also use ``MaterialList`` for a supplied
collection of media, ``MaterialRange`` for a range of bulk properties
or ``MaterialCrim`` for a mixture with a dispersive component. Use a
single material ID and ``n_materials=1`` to vary only the surface.

The generator builds a smooth spatial pattern from random numbers by
weighting the Fourier components with a power law. The exponent
``frac_dim`` changes the balance of large and small features. The positive
weights change how stretched these features are in each direction.
Neighbouring elements usually have similar moisture. Each triangle or
tetrahedron samples this pattern at its centre and gets one bulk law.
The bin boundaries follow the elements. The soil surface itself is fitted
by Gmsh.

Shape the surface
-----------------

.. code-block:: python

   face = dict(p1=(0, 0.10, 0), p2=(0.40, 0.10, inf), fractal_box_id="ground")
   region.add(g.AddSurfaceRoughness(
       **face, frac_dim=1.3, weighting=(1, 1), limits=(0.082, 0.118), seed=43,
   ))
   region.add(g.AddSurfaceWater(**face, depth=0.099))
   region.add(g.AddGrass(
       **face, frac_dim=1.5, limits=(0.127, 0.152), n_blades=15, seed=44,
   ))

* Roughness uses a separate random height pattern on one complete box
  face. The limits give absolute coordinates in metres. In 3D a
  triangulated surface joins the height samples. In 2D they form a
  broken line.
* The water level is an absolute coordinate within the roughness limits.
  Water fills depressions up to this level. Exposed high points remain dry.
* Each blade is a flat tapered inclusion extending into the soil. In 3D
  its horizontal orientation is chosen from the grass seed. The grass
  limits give absolute tip coordinates. With a flat surface at 10 cm,
  tips at 12.7 to 15.2 cm give blades 2.7 to 5.2 cm tall. Sites where
  the ground exceeds the maximum tip height are excluded. The roots
  extend up to one quarter of the blade height below it. In 2D each
  blade extends along the invariant axis. The built-in grass and water
  materials each have a Debye relaxation. Grass requires the positive
  side of the box.
* Keep the seeds and ``terrain_intervals`` fixed when refining the DG
  mesh. The default is eight roughness intervals per active direction
  and twice as many intervals in the moisture pattern. A new seed changes
  the arrangement. The DGTD and Yee generators use independent sampling,
  so matching seeds across solvers do not imply identical ground.
* Thin blades and small slivers left by water can control the stable time
  step and mesh cost. Inspect the geometry before a long simulation.
  In a subgrid, keep heterogeneous terrain clear of the coupling shell.
  See :doc:`dgtd_layers` for flat layers crossing that shell.

Illumination of a layered model
-------------------------------

On CPU and CUDA, ``DiscretePlaneWaveAxial`` can cross several parallel
layers normal to the propagation direction. For example, with propagation
along x, use planes of constant x. Both sides of the total-field box must
agree on the same one-dimensional profile. A buried target or an irregular
surface can be entirely inside the box. Keep injection faces outside PML.
For an oblique wave use a single isotropic background and specify its
``material_id``.

The waveform specifies the incoming electric amplitude at the upstream
end. The first and last media extend away from the box. For lossy,
dispersive or layered illumination the solver evaluates the complex
impedance and propagation constant of each material, including its
electric poles. A reflection recursion accounts for multiple echoes.
An exponentially windowed inverse transform produces electric and
magnetic time histories at the mesh cuts. These are interpolated at each
field stage with the local first-arrival delay. This stores two histories
per distinct projected depth. A gated source must span at least one
waveform interval. Reduce the time step to check convergence for short
pulses. Incident-flux, scattering-width and RCS normalizations require
a uniform lossless reference medium.

Distinguishing objects made of one material
-------------------------------------------

Give a bulk solid a ``tag``, for example
``g.Box(p1=lo, p2=hi, material_id="sand", tag="sample")``.
Use names distinct from the material and wall IDs. In 3D the physical
volume name identifies the object, and the ``materials`` mapping gives its
material. In 2D the ``tri_tag`` and ``tri_tag_names`` datasets distinguish
objects that share a ``tri_group``. The preview also includes ``TagID``.
Use tags on filled volumes with one bulk material. Use the physical
surface groups to distinguish walls.
