CST frequency-domain projects with standalone DGTD
==================================================

Inspect a self-contained tetrahedral **HF Frequency Domain** project,
then run gprMax in the same environment with Gmsh installed.

.. code-block:: console

   python -m gprMax.toolboxes.cst guide.cst --inspect
   python -m gprMax.toolboxes.cst guide.cst --output network.cst

Choose an unused output name. Keep ``network.cst`` and ``network/Result/``
together when opening the output in CST. The original file is unchanged.
Review the evaluated material laws and any fit errors with ``--inspect``.
For projects with materials, each solve directory in ``network_dgtd/``
includes ``materials.json`` alongside the fields and stopping checks.

See the `toolbox guide <../../../docs/source/inc_CST.rst>`_ for supported
model history, materials, discrete line, sheet and volume feeds, modes,
arrays, scattering and solver controls. The `validation report <../../../docs/source/CST_validation.rst>`_
includes measured discrepancies and files for reproducing the comparisons.
