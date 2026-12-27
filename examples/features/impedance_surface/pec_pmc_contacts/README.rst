Copper in contact with PEC and PMC
===================================

Place a copper block between perfect electric conductor (PEC) and
perfect magnetic conductor (PMC) volumes. The model places one electric
field probe on each contact and another on the exposed copper face.

Inspect the contacts
--------------------

Run these commands from the directory containing ``examples/``. The first
command builds the geometry only. Open
``results/pec_pmc_contacts/pec_pmc_contacts.vtkhdf`` in ParaView to check
the positions before running the CPU solve.

.. code-block:: console

   python examples/features/impedance_surface/pec_pmc_contacts/pec_pmc_contacts.py --geometry-only
   python examples/features/impedance_surface/pec_pmc_contacts/pec_pmc_contacts.py
   python examples/features/impedance_surface/pec_pmc_contacts/plot_results.py

Open ``results/pec_pmc_contacts/traces.png``. The plotter uses each
receiver's ``Name`` attribute in ``pec_pmc_contacts.h5`` to identify its
location.

.. image:: figures/traces.png
   :alt: Nonzero tangential electric field in air and coincident zero traces at the conductor contacts

The tangential electric field vanishes at the PEC contact. In this model
the PMC contact probe also records zero. The exposed face has a nonzero
response. The PMC volume uses the constrained magnetic-field
discretization. These contact measurements alone do not establish the
reflection phase of an isolated PMC boundary.

Try a symmetry plane
--------------------

Move the block to the x = 0 face and impose PMC symmetry. A fourth probe
records ``Ey`` on the symmetry plane. Use a new directory so you can keep
both results.

.. code-block:: console

   python examples/features/impedance_surface/pec_pmc_contacts/pec_pmc_contacts.py --symmetry pmc --output-dir results/symmetry

Read ``rxs/rx4/Ey`` from ``results/symmetry/pec_pmc_contacts.h5``.
To change the symmetry condition to PEC, use ``--symmetry pec``.
