<!--
Please read CONTRIBUTING.md and AI_GUIDELINES.md. Keep this proportionate.
Use "Not applicable" with a reason where appropriate; a documentation-only change
does not require solver validation. Without Write access, keep one open
PR at a time (including drafts) unless an exception has been agreed.
Do not mark proposed, skipped or unavailable tests as passed.
-->

## Problem and intended behaviour

<!-- Small fix or documentation correction: give the reproducer or reference.
Otherwise link the maintainer's agreement on scope and validation.
Explain the expected and existing behaviour. If you have other open PRs,
identify the one to review first. -->

## Change and compatibility

<!-- Explain why the fix is correct and what is deliberately unchanged.
Identify any changes to valid inputs, geometry, physics, timing, seeded results,
output files or consumers. Mention shared paths beyond the original reproducer. -->

<!-- For substantial code changes, point to the entry point and explain the
reading order, what each part owns and why a simpler change would not work.
Note any deliberate exceptions to the size guidance. Keep the scientific
assumptions in the code or docs, not just here. -->

## Validation evidence

<!-- Record the commit tested and relevant environment/build details. Include
exact commands and outcomes, or link reproducible logs/CI jobs at that revision.
For a bug fix, show the regression fails before and passes after the change,
with neighbouring valid cases as controls. Justify numerical tolerances or
reference changes. Separate your own results from evidence supplied by others. -->

<!-- If solve time could change, give before/after timings and variation,
including with new options disabled. For any repeatable slowdown, document
the cost, alternatives tried and maintainer agreement required before merge
(see Solver performance in CONTRIBUTING.md). -->

## Coverage gaps and remaining risks

<!-- State what was not tested and why, including relevant supported GPU, MPI,
subgrid, precision or platform paths. Provide runnable tests for hardware you
cannot access. State "None identified" only after considering affected paths. -->

## Documentation and release notes

<!-- Link changes to documentation, examples or release notes, or explain why
none are needed. Flag intentional compatibility changes for the maintainer. -->

## Readiness for review

- [ ] I can explain the design, assumptions and compatibility of this change.
- [ ] Relevant regression/behaviour tests and valid controls are included, or the alternative validation is explained.
- [ ] Actual validation results, tested revision and remaining gaps are recorded above.
- [ ] Documentation and release-note needs have been addressed.

<!-- Passing checks and checked boxes do not replace review of correctness.
Designated maintainers using the temporary self-merge provision must also record
their final revision sign-off as described in CONTRIBUTING.md. -->
