# Collaboration and repository boundaries

## Working together

Use an Issue to agree on the goal, owner, and completion criteria before starting substantial work. Keep each pull request focused on one experiment or documentation change.

1. Invite trusted teammates with **Write** access; reserve **Admin** for repository managers.
2. Contributors update `main`, then create a short-lived branch such as `feat/translation-baseline` or `docs/data-provenance`.
3. Push the branch to this repository and open a pull request targeting `main`. Contributors without repository access can use a fork.
4. Link the Issue, summarize the change, and state what was run or what prevented a full reproduction.
5. Request review from a collaborator other than the author. Resolve review threads, wait for required checks, and merge only after approval.
6. Delete the branch after merge and close the Issue.

Do not push directly to `main`. Assign one owner to a notebook at a time; notebooks are difficult to merge when edited concurrently.

## Recommended `main` branch protection

This PR documents the recommended settings but does not enable them. `main` remains unprotected until a repository admin applies the rule in GitHub settings.

Configure protection after the notebook-validation workflow has run on `main` at least once, so GitHub can offer its check as a required status.

In **Settings → Branches** (or **Settings → Rules → Rulesets**), add a rule targeting `main` with:

- Require a pull request before merging.
- Require at least one approval from someone other than the author; dismiss stale approvals after new commits.
- Require conversation resolution.
- Require the `Notebook validation / validate` status check.
- Block force pushes and branch deletion.
- Apply the rule to administrators too, if the team has another reviewer available.

The rule makes PR review the normal merge path while allowing collaborators with Write access to push their feature branches. If only one person is actively contributing, arrange a second reviewer before requiring an approval.

## Experiment and artifact policy

This repository is for experiment source, notebooks, and supporting documentation. Keep raw datasets, trained weights, caches, and deployment runtime artifacts out of Git. Document reproducibility requirements and obtain data only from sources whose license and terms permit the intended use.

The binaries removed in this cleanup remain in earlier Git commits. This PR does not rewrite shared history; shrinking historical clone size would require a separately coordinated history rewrite.

## Future launchpad boundary

The current showcase application has been removed. The planned launchpad should be a separate component with independently versioned and deployed microservices. It should consume explicit, versioned model artifacts through stable input/output contracts; it should not import notebook state, execute notebooks, or require the experiment environment to run in production.

Before implementation, agree on artifact metadata (source commit, training configuration, dataset provenance, license, checksum), service API contracts, access controls, resource limits, and deployment ownership. Keep the research environment and each service's runtime dependencies isolated.
