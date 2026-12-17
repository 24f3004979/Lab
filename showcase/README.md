# LAB Showcase

A metadata-driven research showcase and local inference application. All new code, configuration, and dependencies are isolated in `showcase/`; model adapters reference original artifacts read-only and never execute notebooks.

## Run the showcase

Install the isolated backend environment and frontend dependencies once:

```bash
cd showcase
uv sync --project backend
npm install
```

Then run both frontend and inference API together:

```bash
npm run dev
```

The site opens at the Vite URL (normally `http://127.0.0.1:5173`). The API is at `http://127.0.0.1:8000`; its health endpoint is `/api/inference/health`.

The API uses the repository's fixed local artifacts and binds to localhost. `pickle` and `joblib` are executable serialization formats, so do not replace these files with untrusted artifacts or expose the inference service to untrusted networks.

## Inference availability

- **Antariksha Chakshu:** four-class satellite image prediction; requires the local pickle opt-in.
- **Digit Recognition:** 28×28 image classification; requires the local joblib opt-in.
- **Customer Churn:** submit ordinary customer fields. The adapter rebuilds the notebook's encoder from its original CSV and split before using the saved checkpoint.
- **Face Generation:** compare CNN and MLP generators and optionally score samples with their corresponding discriminator checkpoints.
- **Sentiment Sequence Models:** text classification using the vocabulary and model metadata in the saved checkpoint.
- **Brain MRI, Workspace Price Tier, and RNN vs LSTM:** inference is unavailable because the repository does not contain trained artifacts and required preprocessing state. The UI explains the limitation instead of fabricating predictions.

The API uses `torch.load(..., weights_only=True)` for tensor checkpoints. Uploads are restricted to JPEG, PNG, or WebP, capped at 8 MiB and 16 megapixels. Inputs are validated and there are no notebook execution or arbitrary filesystem routes.

## Build, test, and validate

```bash
npm test
npm run test:inference
npm run build
npm run lint
```

## Deploy

The frontend can be deployed as static files (`npm run build`, output `dist/`). Inference is intentionally a separate local service; a public deployment requires a separately secured inference host and explicit deployment configuration.

## Content workflow

Add or edit entries in `src/content/projects.json`, `experiments.json`, `models.json`, `notes.json`, and `updates.json`. Keep IDs stable and source paths relative to the LAB repository root. `npm test` checks source existence and record references.
