# Backend quick start

## 1. Configure environment

From the repository root:

    cp .env.example .env
    cp backend/.env.example backend/.env

Replace every placeholder. Use a unique random value for POSTGRES_PASSWORD and JWT_SECRET_KEY. Set INITIAL_ADMIN_PASSWORD to a strong password of at least 12 characters. Never commit either .env file.

## 2. Start PostgreSQL

    docker compose up -d db

## 3. Install and migrate

    cd backend
    python -m venv .venv
    # Activate the virtual environment, then:
    pip install -r requirements-dev.txt
    python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
    alembic upgrade head

The BGE encoder is downloaded from Hugging Face on the first inference request. The Docker image installs the NLTK resources automatically.

## 4. Train the notebook models

Use `BGE_Base_ANC_Train_Test_Only.ipynb` as the training source of truth. Run it with the working directory set to `major_project/`, and set its dataset path to `Dataset/benchmark_results.csv`. This ensures the notebook writes its four classifiers and target label arrays into `major_project/modelbert/`, the location used by the API.

The notebook generates model artifacts; they are intentionally not committed to Git. The API reports a classifier as unavailable until its matching artifact and label file exist. Keep generated artifacts in a persistent volume or private model-artifact store for deployment.

## 5. Create the first administrator

    python -m app.cli bootstrap-admin

The command is idempotent: if an administrator already exists, it does not create another one. Set the initial credentials in backend/.env before running it.

## 6. Start the API

    uvicorn app.main:app --reload

Health: http://localhost:8000/health
API docs: http://localhost:8000/docs

## Current endpoints

- POST /api/v1/auth/register — create a pending user account.
- POST /api/v1/auth/login — authenticate an active user and set session cookies.
- GET /api/v1/auth/me — return the current user.
- POST /api/v1/auth/logout — clear session cookies.
- GET /api/v1/admin/users/pending — list pending accounts (admin only).
- POST /api/v1/admin/users/{id}/approve — approve an account (admin only).
- POST /api/v1/admin/users/{id}/reject — reject an account (admin only).
- GET /api/v1/models — list the BGE-Base notebook model catalog and readiness (authenticated).
- GET /api/v1/models/{model_key} — inspect a model (authenticated).
- POST /api/v1/models/{model_key}/predict — submit up to 1,000 NL_Query records for inference (authenticated).

The catalog contains MLP, QDA, GBM and proposed ANC for the Level and Execution_Success targets. Inference uses NL_Query only. SQL outputs and evaluation columns are not model inputs.

The frontend must read the non-HttpOnly csrf_token cookie and send its value as X-CSRF-Token on cookie-authenticated POST/PATCH/DELETE requests. Use HTTPS and COOKIE_SECURE=true in production.
