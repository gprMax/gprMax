=================
Regression models
=================

This directory contains larger behavioural and diagnostic model matrices that
do not use an independent analytical reference solution. They exercise
expected solver behaviour and are separate from the analytical cases in
``testing/validation`` and the focused automated tests in ``tests``.

See the `eigenmode tests <../eigenmode/README.rst>`_ for waveguide fixtures,
modal tracking checks and source diagnostics.

``impulse_response`` verifies receiver histories synthesised from one impulse
run against separate direct FDTD runs using several built-in waveforms. Run
it from the repository root with::

    python -m testing.regression.impulse_response.validate_waveform_synthesis
