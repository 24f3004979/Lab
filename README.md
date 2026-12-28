# LAB

LAB is a collaborative workspace for learning machine learning through research notes, reproducible experiments, and project notebooks. This repository focuses on experiment development; it does not host model-serving applications or trained model binaries.

## Repository map

- `experiment/foundations/` — foundational implementations and explanations.
- `experiment/project_sheets/` — applied experiments and paper explorations.
- `experiment/docs/` — reference notes and learning documentation.
- `docs/` — repository-wide collaboration and architecture guidance.
- `scripts/` — lightweight repository validation tools.

Datasets, generated caches, and trained model artifacts are intentionally kept out of Git. Experiments that need them should document how to obtain or regenerate them, including their license and version.

## Get started

The notebook environment is managed with `uv` and Python 3.12 or newer:

```bash
cd experiment
uv sync
```

Open notebooks under `experiment/` with Jupyter or an editor configured to use the environment created by `uv`. Individual notebooks may require datasets or other setup; check their introductory cells and documentation before running them.

## Collaborate

Work from an issue on a short-lived branch and open a pull request into `main`. See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/COLLABORATION.md](docs/COLLABORATION.md) for the team workflow and recommended `main` branch protection.

## Future deployment direction

Model deployment is intentionally outside the current experiment workspace. The planned launchpad should be a separate, independently versioned component made of small services that consume documented model artifacts through explicit interfaces; it must not execute notebooks. See [docs/COLLABORATION.md](docs/COLLABORATION.md#future-launchpad-boundary) for the proposed boundary.
