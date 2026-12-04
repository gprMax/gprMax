# Contributing to gprMax

Thank you for your interest in contributing to gprMax, we really appreciate your time and effort!

If you’re unsure where to start or how your skills fit in, reach out! You can ask us here on GitHub, by leaving a comment on a relevant issue that is already open.

Small improvements or fixes are always appreciated.

If you are new to contributing to [open source](https://opensource.guide/how-to-contribute/), this guide helps explain why, what, and how to get involved.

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
8. Run the following command before you commit your changes to ensure that your code is formatted correctly:

    ```bash
    pre-commit run --all-files
    ```
9. Make the changes you want to make and then add
   ```bash
   git add .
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

> NOTE: Be sure to incorporate the latest `upstream/master` before making a pull request!

## Feature and Bug reports

We use GitHub issues to track bugs and features. Report them by opening a [new issue](https://github.com/gprMax/gprMax/issues).

## Code review process

Use the [pull request template](.github/pull_request_template.md) to explain the
problem, the change and its validation. Keep changes focused and prefer a simple,
readable fix over unrelated refactoring or new dependencies. Discuss substantial
features, changes to numerical methods or changes to accepted inputs with the
maintainers before implementing them.

A draft PR is welcome for early discussion. Mark it ready for review when the
implementation and the available validation are complete, with any remaining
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
* **Performance changes:** provide comparable measurements with the same model,
  hardware and precision, and verify that numerical results and peak memory
  remain acceptable. Separate build/start-up time from solve time when relevant.

If hardware or other resources are unavailable, provide runnable tests and list
what has not been run. A maintainer may arrange the missing validation; this is
not a reason to claim support or correctness without evidence. Before merging,
the maintainer must assess the remaining coverage gaps and record the rationale
for any accepted limitation. Unresolved correctness concerns block merging.

Passing CI is necessary but not sufficient. The standard checks do not exercise
every physical configuration or hardware backend. Review the actual jobs, skips
and results. Investigate failed or cancelled required checks and rerun them;
do not remove a check or weaken its assertions merely to obtain a green result.

### Responsibilities and review outcomes

Contributors are responsible for understanding their changes and providing the
validation evidence, including when using AI-assisted tools. Maintainers review
the reasoning, compatibility and evidence; submission does not transfer the
responsibility for completing an untested implementation to the maintainers.
Automated assistance is not independent human approval.

External contributions require maintainer review before merging. Missing evidence
normally leads to a request for specific tests or a return to draft status.
Confirmed regressions must be addressed with suitable regression tests and valid
controls, rather than successive special cases without a coherent explanation.
Seek an independent domain review for high-risk numerical or physics changes
where possible, even when the temporary provision below applies.

Maintainers may close a PR that is out of scope, duplicates another solution, has
unresolved correctness issues, or remains unvalidated after clear feedback. State
the reason and what evidence or revised approach would allow reconsideration.
Early drafts and a contributor's lack of particular hardware are not, by
themselves, reasons to reject a contribution.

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
