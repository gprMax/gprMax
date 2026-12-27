.. _dgtd-mixed-precision:

Mixed field precision
---------------------

For a standalone CPU or CUDA solve, select

.. code-block:: python

   region.add(g.DGTDSolver(field_order=2, precision="mixed"))

The solver stores field values and Runge–Kutta residuals in FP32. Geometry,
material and aperture preparation, sparse operator coefficients, local
updates and modal projections use FP64 arithmetic. The default ``"native"``
uses double precision on CPU and CUDA. The mixed option is independent of
the Yee precision settings in ``g.run``. Distributed MPI solves,
Yee-coupled DG patches and Metal keep their native precision.
Mixed precision retains the usual integrator selection. For AB3 and
LTS-AB3 the 3D donor histories use FP32 unless required by dynamic walls.
Planar AB3 stores rate histories and evaluates them in FP64.

For planar runs the sparse operator reads FP32 state directly. Straight
3D CUDA tetrahedra can load FP32 fields directly into the warp-based
Maxwell kernel. The general 3D path uses a synchronized FP64 working
buffer for operators such as mapped elements, PML, dynamic walls, voltage
constraints and radiation monitors. This buffer also lets the CPU reuse
its OpenMP kernels. Check ``mixed_operator_buffer`` on the 3D ``/dgtd``
group before estimating memory savings. The ``field_precision`` and
``operator_precision`` attributes distinguish storage and arithmetic.
``final_fields`` is saved as FP32 for mixed solves.

Compare with a native solve on the same mesh, time step and integrator
before relying on small reflected fields or long resonant decays. Repeated
rounding can matter when a field increment is small relative to the stored
field. The CPU and CUDA comparisons in
``tests/dgtd/test_mixed_precision.py`` cover triangular and tetrahedral
transients, receiver traces and hard voltage constraints.
