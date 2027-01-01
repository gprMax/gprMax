# Writing maintainable gprMax code

Write for the scientist who will have to explain, check and change this code
without the original conversation. These rules apply to people and coding
agents alike. The contributor must understand the implementation and its
evidence well enough to review it without the agent.

**Scope: new code and the behaviour you change.** Follow local conventions at
existing boundaries. Do not rename, reformat or reorganise unrelated code to
meet this guide. A review of existing code is not permission to rewrite it.

## Before writing code

1. Read the [contribution policy](CONTRIBUTING.md). State the problem, the
   intended result and what must stay the same. For a bug, reproduce it on the
   current base. Ask before changing an ambiguous physical or API convention.
2. Trace one representative input through its implementation, outputs and
   readers. Check for an existing operation, test or example that already
   meets the need. A combination of primitives may need an example, not a
   new command. Explain what a new abstraction, dependency or option buys.
3. For a substantial change, sketch the entry point, responsibilities, data
   passed between them, cost and independent check **before** implementation.
   Use a few sentences in the agreed issue or PR, not a second design document.
   Keep unrelated cleanups, new features and bug fixes separate.

## Organise the code around responsibilities

- Give a module one purpose that you can name. Put a new, independently
  testable calculation beside its callers in a domain-specific module if it
  would otherwise bury the main operation. Do not create a generic utilities
  file or a class for every function. Use a class for coherent state and
  behaviour with a clear lifetime.
- When extending a large file, keep the local fix local. For a new
  responsibility, prefer a focused module with an explicit interface over
  another branch in a long function. Keep dependencies one way: for example,
  a numerical helper should not import a command parser to find its inputs.
- Keep one readable entry point showing the sequence of operations. Extract
  a step when it has a meaningful name, inputs and result. A reviewer should
  see **what runs, in what order and what changes** without following a chain
  of pass-through helpers. Prefer direct calls and early exits over nested
  branches, mode flags and indirect dispatch.
- Separate parsing from the model it describes. Parse syntax at the boundary;
  share physical rules between hash commands and the Python API. Resolve
  invariant geometry and coefficients at build time. Keep time stepping in
  the solver, field operations in the relevant kernels, and plotting out of
  the solve. Use the same units, argument order and conventions across backends.
- Make state ownership explicit: who allocates, mutates, resets and releases
  it, including on failure and between scenes. Distinguish shared inputs from
  per-run buffers. Avoid hidden global settings and mutations of cached arrays.
- Validate where the information is available. Reject demonstrated invalid
  inputs, not merely unusual ones. Catch specific failures; include the input
  and reason in the exception, not only in a log. Preserve the original cause.

**Example:** [`Solver._solve`](gprMax/solvers.py) shows the order of field
updates, source injection, halo exchange and sampling. A transmission line
reads the completed magnetic half-step, including received halo values. Keep
that dependency visible even if the sampling calculation itself is extracted.

## Naming and interfaces

Use these defaults for new Python and Cython names. Match existing public
spellings, compiled interfaces and kernel conventions where they already exist.

| Name | Convention | Example |
| --- | --- | --- |
| Module or package | Short, descriptive `snake_case` | `receiver_identity.py` |
| Class or exception | `PascalCase` noun; end errors in `Error` | `PortPowerSpectrum`, `InvalidPortError` |
| Function or method | `snake_case` verb describing the result or effect | `validate_time_window`, `reset_run_state` |
| Variable, argument or attribute | `snake_case` noun with physical meaning | `source_delay_s`, `local_cell_index` |
| Boolean | Read as a test | `is_active`, `has_halo` |
| Module constant | `UPPER_SNAKE_CASE` | `MAX_RETRIES` |
| Non-public helper | One leading underscore | `_sample_voltage` |

Keep conventional notation such as `Ex`, `Hy`, `dt` and loop indices
`i, j, k` where their meaning is local and clear. Distinguish metres from
cells, seconds from samples, and global from local indices at conversions.
Prefer `receiver_voltage` to `result2`. Do not rename an existing keyword,
hash command, import or HDF5 field for style.

## Document the scientific contract

- Start each new module with its purpose. Give public classes and functions
  docstrings stating the behaviour a caller relies on. Add useful types at
  boundaries. For non-trivial internal steps, explain assumptions the signature
  cannot express. Follow the surrounding docstring style.
- Where relevant state units, array shape and axis order, precision, coordinate
  frame, Yee staggering, time level, valid ranges, return values, mutation and
  failure modes. Explain signs, endpoint conventions, tolerances and numerical
  constants. Verify any cited equation or reference for a non-obvious method and
  explain how its notation maps to this implementation.
- Comment **why** next to the decision. Keep longer derivations in linked
  documentation. Do not narrate assignments, leave prompt history or claim
  support the tests do not demonstrate. Update affected API, hash command,
  output and example documentation with the change.

For example, “update the field” does not explain the following distinction.
[`VoltageSource.impose_electric_field`](gprMax/sources.py) documents that
sample zero initialises the electric field and sample `n + 1` prescribes it
after the update. **An active zero voltage clamps the edge; an inactive source
releases it.** Test both cases. A check of waveform amplitude alone would
miss this distinction.

## When to reconsider size

These are prompts for human review, not merge gates or reasons to rewrite
existing code. Use approximate source lines, not a new counting tool.

| New or substantially rewritten code | Question before hand-off |
| --- | --- |
| Function above 80 lines | Can a named step be tested independently? |
| Function above 150 lines or module near 1,000 lines | Explain the boundary or split distinct responsibilities. |
| PR above 300 production lines added plus removed | Give a reading order and explain why the parts belong together. |
| PR likely to exceed 1,000 changed production lines | Agree a staged design with maintainers before implementing. |

Count tests and documentation separately. Keep a coherent numerical stencil,
geometry specification or hot loop together when splitting would obscure the
physics or slow it down. Never compress statements, strip comments or split a
fix from its tests to hit a number. Even a one-line sign change needs evidence.

## Protect performance

Identify work per model, time step and cell. Select optional paths at setup
where possible. Reuse buffers and precompute invariants. Avoid Python loops
over cells, full-grid temporaries, repeated validation, extra kernel launches,
device transfers, synchronisation and MPI exchanges unless justified. Preserve
data dependencies and the project's precision choices.

Profile before optimising. Measure affected phases, including setup, I/O and
peak memory when relevant. Follow the [solver performance policy](CONTRIBUTING.md#solver-performance)
for any possible change in solve time, including with new options disabled.
Preserve numerical correctness. A repeatable slowdown needs explicit
maintainer agreement, even for a change made to improve readability.

## Reviewing existing code later

For a review, report the location, what is difficult to verify, the risk and
the smallest useful change. Distinguish a demonstrated defect from a readability
concern. For example, flag a function that parses inputs, advances fields and
writes output because it is hard to test any one step in isolation, not simply
because it is long.

For a separately agreed refactor, capture existing behaviour first. Move one
responsibility at a time, preserve public imports and on-disk formats, and
compare results and cost before and after. Keep changes to physics, defaults
or references out of a structural refactor. If existing behaviour looks wrong,
report it separately.

## Before handing off

1. Review the full diff against the intended base. Remove exploratory code,
   unrelated formatting and duplication. Can another developer follow one
   input to its output and explain both the method and the names?
2. Rebuild affected native code and verify which build ran. Reuse small
   fixtures and parameterise related cases. Test observable behaviour, the
   original failure and a valid control. For physics use an independent
   reference or invariant, not a copy of the implementation. Check a nonzero
   signal as well as leakage. Compare raw amplitude and timing before any
   normalisation or alignment; explain each adjustment.
3. In the PR, identify the entry point, intended change, compatibility and
   [validation evidence](CONTRIBUTING.md#evidence-required-for-a-change).
   Distinguish actual runs, skipped cases and third-party results. Keep private
   models, credentials, local paths and agent transcripts out of the patch.
   Leave approval, merging and releases to the maintainers.
