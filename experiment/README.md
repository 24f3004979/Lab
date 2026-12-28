# Experiments

This directory contains learning materials and research experiments. It is the core of LAB; deployment and model-serving applications are not part of this workspace.

## Layout

- `foundations/` — implementations of core ideas, such as backpropagation.
- `project_sheets/` — applied experiments, including vision, language, time-series, and translation work.
- `docs/` — reference material and conceptual notes.
- `pyproject.toml` and `uv.lock` — the Python environment used by the experiments.

## Setup and reproducibility

Use Python 3.12 or newer and install the locked environment:

```bash
uv sync
```

Run notebooks from a fresh kernel when practical. Each notebook should explain its purpose, required data, preparation steps, and known limitations. Datasets and generated outputs are not checked into Git; follow the source notebook's instructions and verify that the source permits the intended use.

The project environment includes packages used across different experiments and can be large. A future dependency cleanup should be based on notebook usage rather than removing packages speculatively.

Trained model files and caches are intentionally excluded from the repository. Record enough configuration and data provenance to regenerate a result; do not make a notebook depend on a hidden local artifact.
