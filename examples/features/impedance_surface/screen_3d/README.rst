Scattering from a copper screen and an oblique cylinder
=======================================================

Compare the field behind a finite copper plate with the field in air.
Then replace the plate with a copper cylinder tilted along all three
axes. All three runs use a 10 GHz Ricker pulse and the same clock.

Run and plot
------------

From the directory containing ``examples/``, run the two commands below.
Add ``--gpu 0`` or ``--metal`` to the first command to select an accelerator.

.. code-block:: console

   python examples/features/impedance_surface/screen_3d/screen_3d.py
   python examples/features/impedance_surface/screen_3d/plot_results.py

The script writes ``air.h5``, ``screen.h5`` and ``cylinder.h5`` to
``results/screen_3d/``. The plotter creates ``traces.png`` in that directory.

.. image:: figures/traces.png
   :alt: On-axis traces for the three targets and independent field traces on the screen faces

Read the two probes
-------------------

The first receiver sits behind the target at x = 48 mm. Compare
``rxs/rx1/Ez`` across all three files. The screen blocks the direct wave.
Diffraction around the rim produces a later peak, about 30% of the air
peak for this source and receiver. Moving the probe changes this ratio.

The second probe sits at x = 32 mm on the screen. The two sides carry
independent fields. In ``screen.h5``, ``rxs/rx2/Ez`` is the source side
(mask 9). Its ``ExtraTraces`` attribute points to the far-side trace
(mask 6). The plotting script reads both masks and uses the stored
sampling interval to plot the signals on the same time axis.
