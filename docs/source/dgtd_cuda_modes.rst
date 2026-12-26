.. _dgtd-cuda-modes:

CUDA mode solves for 3D DGTD ports
==================================

Set ``mode_solver="cuda"`` on a 3D DGTD ``EigenmodePort`` to use refined
shift-and-invert Arnoldi with NVIDIA cuDSS. This option controls the
frequency-domain aperture calculation. The ``gpu`` argument to ``g.run``
controls time stepping separately. The default aperture solver is
``"cpu"``, including when time stepping runs on a GPU. FDTD ports and
2D DGTD line apertures use their existing solvers.

Installation and use
--------------------

The optional adapter uses the resident Arnoldi and cuDSS interfaces of
Electromagnetics-FEM 2.0.1. It was tested with revision ``dda467f``,
CUDA 13, CuPy 14 and cuDSS 0.8. The adapter uses private modules, so check
the port tests when changing that dependency. For a local checkout use
the matching extra for your CUDA installation, for example

.. code-block:: bash

   python -m pip install '.[dgtd,cuda]'
   python -m pip install '/path/to/Electromagnetics-FEM[cuda13]'
   python -c 'from fem.common.gpu import require_available; require_available()'
   python -c 'from fem.common._gpu_resident_arnoldi import probe_resident_available as check; check()'
   python -m pytest tests/dgtd/test_cuda_port_modes.py tests/dgtd/test_port_dielectric.py

The FEM package also offers a ``cuda12`` extra. Use one CUDA major version
for CuPy, cuDSS and the loaded runtime libraries. If several GPUs are
available, ``CUDA_VISIBLE_DEVICES`` can restrict the process to one.
The mode solver follows the CUDA time stepper's device selection when
present. Otherwise it uses the active CUDA device. It restores a surrounding
PyCUDA context. Missing dependencies and failed solves raise errors.

In an existing waveguide model, supply the port on a meshed aperture and
keep the usual band, tracking and termination settings. For example,

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=9e9, fmax=11e9, points=9))
   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1,),
       p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
       element_order=2, mode_solver="cuda",
   ))

Each frequency has one complex sparse factorization, reused across Arnoldi
restarts. The shifted solves, basis, refined Ritz vectors and residual
checks run on the device. The CPU assembles the aperture matrices, checks
the full eigenpairs again, constructs physical fields and tracks the modes.
For small apertures, initialization and transfers can cost more than a
CPU solve. Compare several warmed frequencies on the intended mesh.

Inspect ``CrossSectionModeSolver``, ``CrossSectionModeAlgorithm``, ``CrossSectionUnknowns`` and
``CrossSectionTransverseUnknowns`` in the port output to confirm the
solver, algorithm, mixed dimension and transverse vector length. A repeated eigenvalue
can produce a different basis for the same subspace. Compare propagation
constants, field subspaces and normalized observables.

Why the basis can be smaller
----------------------------

Shen, Zha and Podilchak, *CUDA-Accelerated Refined Arnoldi Solver for
Periodic Electromagnetic Structures*, use a quadratic pencil for the
periodic 3D field. For their companion form, applying the shift-invert
operator to :math:`[v_1;v_2]` can be done by solving

.. math::

   (A_0 + \sigma A_1 + \sigma^2 A_2) w_1
     &= -(A_1 + \sigma A_2) v_1 - A_2 v_2, \\
   w_2 &= v_1 + \sigma w_1.

This halves the dimension of that sparse factorization. A general
quadratic problem can still have twice as many roots as field unknowns.
Representing both blocks in a shared orthonormal field basis is one way
to reduce Krylov storage.

For a straight DGTD aperture the propagation dependence is known.
With transverse electric field and scaled longitudinal potential the
eigenvalue is already :math:`\lambda=(\beta L)^2`. The mixed matrices are

.. math::

   A=\begin{bmatrix}K&0\\G^T&Q\end{bmatrix},\qquad
   B=\begin{bmatrix}M&G\\0&0\end{bmatrix}=J R,\qquad
   J=\begin{bmatrix}I\\0\end{bmatrix},\quad R=[M\;\;G].

For :math:`S=A-\sigma B`, the CUDA solver iterates on transverse loads with
:math:`T=R S^{-1}J`. Given :math:`Ty=\mu y` with :math:`\mu\ne 0`, recover
:math:`x=S^{-1}Jy` and :math:`\lambda=\sigma+1/\mu`. Substitution gives
:math:`Ax=\lambda Bx`. This retains the longitudinal constraint even when
:math:`Q` is singular and avoids a dense Schur complement. The sparse
factorization has the original mixed dimension and the basis has only
the transverse dimension. The residual criterion uses the full equations,

.. math::

   \frac{\|Ax-\lambda Bx\|_2}{\|Ax\|_2+|\lambda|\,\|Bx\|_2}
       \leq \mathrm{residual\_tolerance}.

The usual cutoff checks, weak Gauss diagnostics and mode tracking still
apply. The port model assumes a uniform guide along the propagation axis.
A periodic Bloch cell requires its own volume formulation.

For small apertures of at most 90 transverse unknowns, the GPU solves
the complete reduced eigenproblem. Larger cuts use Arnoldi. Lossy guides
can have a dominant mode far from the real axis. Both sparse solvers
centre their searches over the material loss range and expand the set of
candidates when the current search radius is too small. Expansion reuses
the sparse factorization and stops with an error if the workspace limit
prevents coverage. This window is an estimate for heterogeneous media and
impedance walls. Check the selected modes and their convergence on the
intended cross section.
