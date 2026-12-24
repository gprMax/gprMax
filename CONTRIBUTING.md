# Contributing to gprMax

Thank you for your interest in contributing to gprMax, we really appreciate your time and effort!

If you’re unsure where to start or how your skills fit in, reach out! You can ask us here on GitHub, by leaving a comment on a relevant issue that is already open.

Please read **Before opening a pull request** first. A useful reproducer or
independent validation of an existing change is as valuable as a new PR.

If you are new to contributing to [open source](https://opensource.guide/how-to-contribute/), this guide helps explain why, what, and how to get involved.

## Before opening a pull request

Search [open and closed PRs](https://github.com/gprMax/gprMax/pulls?q=is%3Apr)
and [issues](https://github.com/gprMax/gprMax/issues) first. If someone is
already working on the problem, offer a test case or review there.

* **Submit directly:** focused documentation corrections and small bug fixes
  that restore established behaviour. For a bug, include a failing example
  on the current base, evidence of the fix and a valid case that still works.
* **Agree scope first:** for a new feature or option, dependency, broad
  refactor, numerical method, performance change, or change to valid inputs,
  physical results, seeded models or file formats, open an issue or discussion.
  Describe the use case, alternatives and validation plan. Wait for a maintainer
  to agree the scope before implementing it. Link that agreement in the PR.
  When unsure, start with the problem, not the patch.
* **One open PR at a time for contributors without Write access**, including
  drafts. Keep other changes on your fork. If you already have several open
  PRs, tell us which to review first. Do not close and resubmit existing work
  to move it up the queue.
* **Exceptions:** repository collaborators with Write, Maintain or Admin
  access, including the organisation owners, may open parallel PRs. This lets
  maintainers respond to regressions and coordinate releases. For an urgent
  fix or agreed parallel work, ask a maintainer about an individual exception
  before opening another PR. An exception to this limit grants no exemption
  from validation, required checks or review.

We normally review **up to three PRs at a time across the project**.
This is a scheduling target, not a limit on urgent maintenance. We
prioritise reproducible regressions, incorrect results and data loss, then
take review-ready contributions in age order within each priority. A waiting
PR has not been rejected. Please do not repeatedly update a waiting branch just
because `master` advanced. Update when asked, when resolving conflicts or
when a base change affects your results. We still require a current branch,
passing required checks and review of the final change before merging.

## How can you help us?

* Report a bug
* Improve our [documentation](https://docs.gprmax.com/en/latest/)
* Submit a bug fix
* Propose new features
* Discuss the code implementation
* Test the current maintained code in the [master branch](https://github.com/gprmax/gprMax/tree/master) of the repository.

## How to Contribute

In general, we follow the "fork-and-pull" Git workflow.

1. Fork the gprMax repository
2. Clone the repository
   ```bash
   git clone https://github.com/Your-Username/gprMax.git
   ```
3. Navigate to the project directory.
    ```bash
    cd gprMax
    ```
4.  Add a reference(remote) to the original repository.
    ```bash
    git remote add upstream https://github.com/gprMax/gprMax.git
    ```
5.  Check the remotes for this repository.
    ```bash
    git remote -v
    ```
6. Update your local `master` branch from the upstream repository before creating a feature branch.
   ```bash
   git switch master
   git pull --ff-only upstream master
   ```
7. Create a new branch.
   ```bash
   git checkout -b <your_branch_name>
   ```
8. Make and test the change. Stage only the files or hunks you intend to contribute.

    ```bash
    git add -p
    ```
   Add new files by name using `git add <path>`.
9. Run the hooks on the staged files and review the staged diff. Check and
   re-stage any necessary formatting changes, then rerun the hooks. Keep
   unrelated formatting out of the PR.
   ```bash
   pre-commit run
   git diff --cached
   ```
10. Commit your changes. To contribute to this project
    ```bash
    git commit  -m "<commit subject>"
    ```
11. Push your local branch to your fork
     ```bash
     git push -u origin <your_branch_name>
     ```
12. Submit a Pull request so that we can review your changes

> Start from current `upstream/master`. After submission, follow the review
> process above.

## Feature and Bug reports

We use GitHub issues to track bugs and features. Report them by opening a [new issue](https://github.com/gprMax/gprMax/issues).

## Writing and reviewing code

Follow the [gprMax coding guidelines](AI_GUIDELINES.md) for new and changed
code, whether written by a person or an agent. They cover naming, modular
design, scientific documentation, performance and review size. Existing
code does not need to be rewritten to satisfy them.

If you use an agent, give it the guide before it edits. For example:

> Read AI_GUIDELINES.md and CONTRIBUTING.md. Trace the relevant code path,
> state what must not change and identify a test. Keep the change focused.
> If asked only for a review, report findings without editing.

You must be able to explain the design, numerical assumptions and evidence
yourself. A reviewer should not need access to the conversation with the agent.

## Code review process

Use the [pull request template](.github/pull_request_template.md) to explain the
problem, the change and its validation. Keep changes focused and prefer a simple,
readable fix over unrelated refactoring or new dependencies. Discuss substantial
features, changes to numerical methods or changes to accepted inputs with the
maintainers before implementing them.

Use an issue or discussion for early design questions. Mark an agreed draft
ready when the implementation and available validation are complete, with any remaining
test or hardware requirements stated explicitly. Respond to review questions and
update the evidence when the implementation changes.

### Evidence required for a change

Validation must be proportionate to what the change can affect. A documentation
correction does not require a solver test campaign, but a small change to a
numerical kernel may do so. For a bug fix, provide:

1. A minimal reproducer and the expected behaviour. Explain why the existing
   behaviour is incorrect, rather than assuming that an unusual input is invalid.
2. A regression test that fails before the fix and passes afterwards, plus valid
   neighbouring cases that must keep working. If an automated reproducer is not
   practical, explain why and provide a repeatable validation procedure.
3. Exact test commands, the tested commit, relevant environment and build details,
   and the observed results. Distinguish tests actually run from proposed tests,
   skipped tests and results reported by someone else. Rebuild compiled extensions
   when their sources change; a new checkout alone is not a new binary.
4. A compatibility assessment: identify changes to accepted inputs, geometry,
   source and receiver behaviour, numerical results, seeded reproducibility,
   output files or downstream processing. Document intentional changes and add
   release notes where appropriate.

For new functionality, provide tests of the intended behaviour and its interaction
with existing functionality. Do not update reference results or relax tolerances
merely to make tests pass: explain the physical or numerical reason for any change
and justify the acceptance criteria.

### Choosing the validation

Test the paths affected by the implementation, including shared code, not only
the example that originally failed. In particular:

* **Input and geometry changes:** check valid as well as invalid inputs, API and
  hash commands where applicable, cell placement and rounding, rigid/averaged
  components, and relevant 2D, 3D and subgrid cases. Do not reject previously valid
  models without an explicit compatibility decision.
* **Physics, sources and boundaries:** use an appropriate analytical solution,
  established physical benchmark or independently justified invariant. Check
  relevant polarisations, faces, source timing, ports and boundary interactions.
  Backend agreement alone does not establish physical correctness.
* **Execution and acceleration:** check affected supported CPU, GPU, MPI and
  subgrid paths. State precision, device and rank configuration where relevant.
  Do not require unsupported combinations simply to fill a test matrix.
* **Outputs and toolboxes:** verify identities, dimensions, units, timing and
  compatibility with the affected readers or plots, not just successful file
  creation or a plausible-looking image.
* **Solver performance:** for any change that could affect solve time, follow
  the [benchmark and review requirements](#solver-performance) below.

If hardware or other resources are unavailable, provide runnable tests and list
what has not been run. A maintainer may arrange the missing validation; this is
not a reason to claim support or correctness without evidence. Before merging,
the maintainer must assess the remaining coverage gaps and record the rationale
for any accepted limitation. Unresolved correctness concerns block merging.

Passing CI is necessary but not sufficient. The standard checks do not exercise
every physical configuration or hardware backend. Review the actual jobs, skips
and results. Investigate failed or cancelled required checks and rerun them;
do not remove a check or weaken its assertions merely to obtain a green result.

### Solver performance

Preserve solve speed for existing models across fixes, features and refactoring.
Models that do not use a new feature should not pay for it on every time step.
Look for opportunities to remove repeated work in the code you touch. Verify
speed-ups without sacrificing accuracy, stability or requested outputs.

When solve time could change:

1. Compare the base and proposed revisions on the same hardware with equivalent
   builds, precision, thread and MPI rank counts, grid, time steps and outputs.
   Use a representative model for each affected solver path. For an optional
   feature, compare the disabled path with the base and measure the extra cost
   of enabling it separately. Include an unaffected model for shared code.
2. Warm up, then repeat runs long enough to distinguish a change from noise.
   Wait for GPU work to finish before stopping the timer. For MPI, report
   the elapsed time of the slowest rank.
   Report the revisions, commands, run count, median solve times and spread.
   Separate setup, compilation and output from solving. Check peak host and
   device memory. If moving work between phases, also compare total time.
3. Check the numerical results. Report regressions per model and backend;
   a gain on one does not cancel a loss on another.

**A repeatable slowdown beyond run-to-run variation blocks merging.** An
exception requires explicit maintainer agreement recorded in the PR before
merge. Show why the cost is necessary for the feature or correction and why
no practical alternative preserves both speed and correctness. Identify the
affected models, quantify the cost and describe alternatives tried. Discuss
expected costs before committing to a design.

### Responsibilities and review outcomes

Contributors are responsible for understanding their changes and providing the
validation evidence, including when using AI-assisted tools. Maintainers review
the reasoning, compatibility and evidence; submission does not transfer the
responsibility for completing an untested implementation to the maintainers.
Automated assistance is not independent human approval.

External contributions require maintainer review before merging. A designated
area maintainer can review and approve another contributor's work in that area.
For shared solver paths, changes affecting other areas or changes to published
interfaces, also involve a core maintainer. Ask for specialist review explicitly
when the relevant code lives in a shared file.

Area responsibility is a review assignment, not a path-specific access grant.
Authors cannot approve their own PRs. The only exception to independent
approval is the limited self-merge provision below. Neither permission to open
multiple PRs nor assignment as a code owner grants that exception.

Missing evidence normally leads to a request for specific tests or a return
to draft status. A draft still counts towards the open PR limit.
Confirmed regressions must be addressed with suitable regression tests and valid
controls, rather than successive special cases without a coherent explanation.
Seek an independent domain review for high-risk numerical or physics changes
where possible, even when the temporary provision below applies.

Maintainers may close a PR that is out of scope, duplicates another solution, has
unresolved correctness issues, or remains unvalidated after clear feedback. State
the reason and what evidence or revised approach would allow reconsideration.
Early drafts and a contributor's lack of particular hardware are not, by
themselves, reasons to reject a contribution.

If we need more evidence, we will state what is missing. If there is no reply
or agreed plan after 14 days, a maintainer may close the PR with a route to
reconsideration. This is not automatic. Time waiting for a maintainer, hardware
or CI does not count against a contributor.

### Temporary maintainer self-merge provision

During the current development period, the main maintainers, Antonis Giannopoulos
and Craig Warren, may merge their own PRs without a second maintainer's approval.
This exception applies only to these two maintainers; it is not an automatic
entitlement of every contributor with write or administrator access. Repository
administrators must keep the approval-bypass permissions restricted to these two
maintainers. This provision will be reviewed after the next release.

The exception concerns independent approval only. A PR is still required, all
required checks must pass, appropriate validation and compatibility evidence must
be recorded, and substantive correctness concerns must be resolved. It does not
authorise direct pushes to the default branch or bypassing required checks.

Before self-merging, the responsible maintainer must record a sign-off identifying
the tested final revision and any remaining validation limitations, for example:

> Maintainer self-merge: reviewed revision `<commit SHA>`. Required CI passed;
> validation and remaining limitations are recorded above. No known correctness
> blockers remain.

If the revision changes after sign-off, update the review and affected validation
before merging. Use of the exception is attributable to the human maintainer;
it does not grant an automated tool independent authority to merge. The exception
is not a substitute for maintainer review of someone else's contribution.

These are contribution and review requirements. Enforcement of approvals and
status checks is configured separately in GitHub repository rules; adding this
document or filling out the PR template does not activate those rules.

## Community

Please use [GitHub Discussions](https://github.com/gprMax/gprMax/discussions) for questions, ideas, and general discussion on gprMax, GPR, and FDTD, and [Zulip](https://gprmax.zulipchat.com/) for informal chat with the developers and other users. Our former forum, the [Google Group](https://groups.google.com/g/gprmax), is closed to new posts but remains searchable: many questions are already answered there.

Check out our website [gprmax.org](https://www.gprmax.org/) for more information and updates.
