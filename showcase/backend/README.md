# Local inference API

This API loads only fixed model/data paths from the parent LAB repository and binds to loopback. Run it together with the frontend using `npm run dev` from `showcase/`.

To install the isolated Python environment:

```bash
uv sync --project backend
```

To run only the API:

```bash
cd backend
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The serialized satellite and digit models are local repository artifacts. Do not expose this service to untrusted networks or replace those model files with untrusted artifacts.
