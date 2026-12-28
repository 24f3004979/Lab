# Research and maintenance backlog

## Experiment quality

- Fix hard-coded local paths in project notebooks and use repository-relative or configurable data paths.
- Review notebook prose and organize cells so the research question, method, results, and limitations are clear.
- Audit the translation experiment's data pipeline, then compare its attention-based baseline with a small Transformer using a fixed split and documented metrics.
- Establish repeatable evaluation harnesses before making benchmark claims.

## Repository maintenance

- Reduce the shared Python environment only after checking which dependencies each notebook actually uses.
- Document dataset sources, licenses, versions, and retrieval steps for experiments that need external data.
- Keep model checkpoints, caches, datasets, and deployment artifacts outside Git.

## Future launchpad

- Design a separate launchpad component made of independently deployable services. Define artifact metadata and API contracts before implementation.
- Ensure deployment consumes versioned artifacts and never executes research notebooks.
