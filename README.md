# DualPath — Secure Offline Dual-Path Validation & Private NL-to-SQL Model Workspace

DualPath is a private model workspace for model discovery, benchmark uploads, inference, prediction visualization, and administrator-managed access.

## Repository structure

- frontend/: React + TypeScript + Vite application; deploy this folder to Vercel.
- backend/app/api/: authentication, admin, and model endpoints.
- backend/app/core/: settings and security.
- backend/app/db/ and backend/app/models/: database layer.
- backend/app/services/: model registry and BGE inference adapter.
- backend/migrations/: Alembic database migrations.
- backend/Dockerfile: API container build (repository root is the Docker build context).
- backend/requirements.txt: API runtime dependencies.
- major_project/Dataset/: source benchmark CSV (read-only).
- major_project/model_runtime/: shared ANC estimator; independent of FastAPI.
- major_project/metrics_calculator.py: local notebook metric helper.
- major_project/requirements.txt: notebook and training dependencies.
- major_project/modelbert/: generated model files (gitignored; see its README).
- major_project/train_bge_anc.py: reproducible training entry point.
- major_project/BGE_Base_ANC_Train.ipynb: lightweight Jupyter runner for the training script.
- docker-compose.yml: local full-stack development.
- DEPLOYMENT.md: Vercel frontend and API deployment instructions.

The detailed interactive local notebook is provided as BGE_Base_ANC_Final_Local.ipynb. Save it inside major_project/ after downloading it from the project conversation. It runs without importing the backend.

## Model pipeline

The proposed model uses original NL_Query wording, normalized CLS embeddings from BAAI/bge-base-en-v1.5, deterministic query-structure features, and the Attention Nearest Centroid classifier.

The notebook, training script, and backend use the same query feature ordering and import the same estimator from major_project/model_runtime/anc_model.py. This shared module gives joblib artifacts a stable import path and keeps local notebook training independent of FastAPI.

Targets are Level and Execution_Success. Repeated NL_Query values are checked for conflicting labels and deduplicated before splitting to avoid duplicate-query leakage. The source CSV is not modified. ANC tuning uses training data only; the held-out test split remains untouched.

## Local training

Install the notebook/training dependencies and run from the repository root:

    pip install -r major_project/requirements.txt
    python major_project/train_bge_anc.py

The script and notebooks write classifier files, target label mappings, an embedding cache, and evaluation_metrics.json into major_project/modelbert/. These binary artifacts are intentionally excluded from Git. Keep them in private storage and provide them to the deployed API host.

## Local full-stack run

Copy backend/.env.example to backend/.env and set valid secrets and database credentials. Set POSTGRES_PASSWORD in your shell, then run:

    docker compose up --build

Frontend: http://localhost:3000
API health: http://localhost:8000/health

## Production deployment

See DEPLOYMENT.md. The recommended setup deploys the Vite frontend on Vercel and runs the PyTorch/Transformers FastAPI API as a Docker service. Vercel supports Python/FastAPI, but AI dependency bundles, model weights, cold starts, and function limits need validation before hosting this inference workload in a serverless function.

## Security

Never commit .env files, JWT secrets, database credentials, admin passwords, or private model artifacts. User uploads are treated as data, not executable model code. The model registry is allow-listed and only trusted project artifacts should be loaded.
