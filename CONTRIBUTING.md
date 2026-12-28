# Contributing to LAB

Thanks for helping improve LAB. The repository is centered on machine-learning experiments, foundations, and documentation.

## Team workflow

1. Agree on the goal in a GitHub Issue. Keep the task focused and include how the result will be checked.
2. Create a branch from an up-to-date `main`, such as `feat/translation-transformer` or `docs/notebook-setup`.
3. Make focused commits and push the branch to this repository if you have Write access. Collaborators can contribute directly; outside contributors can use a fork.
4. Open a pull request into `main`, link the Issue, describe the change, and record the commands or notebook steps used to validate it.
5. Request a review from another collaborator. Resolve review threads and merge only after the required checks pass.

Do not develop directly on `main`. Keep pull requests small enough for a teammate to review, and coordinate before editing the same notebook.

## Experiment contributions

- Explain the question, method, data source, and limitations in notebook Markdown.
- Keep notebooks reproducible: state required packages, random seeds where appropriate, and how to obtain data.
- Do not commit raw datasets, trained weights, generated caches, credentials, or bulky notebook outputs. Link to an approved source and document its version, license, and retrieval steps instead.
- Never claim benchmark results without describing the data split, metric, and run configuration.

## Local checks

From the repository root, validate notebook structure with:

```bash
python scripts/validate_notebooks.py
```

For notebook changes, also run the notebook from a fresh kernel when its data and compute requirements permit, and note any steps that could not be reproduced.

## Pull requests and branch protection

See [docs/COLLABORATION.md](docs/COLLABORATION.md) for branch naming, review expectations, and recommended settings to protect `main`.
