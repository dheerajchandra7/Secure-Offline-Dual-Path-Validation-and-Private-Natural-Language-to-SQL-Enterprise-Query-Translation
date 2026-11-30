# Deployment guide

## Recommended layout

- Frontend: Vercel (React + Vite static build).
- API: persistent Docker web service (Render, Railway, or another container host).
- Database: managed PostgreSQL.
- Model files: private persistent storage or object storage. Binary model artifacts are intentionally excluded from Git.

The BGE encoder loads lazily and downloads BAAI/bge-base-en-v1.5 on first inference unless the Hugging Face cache is pre-populated. Expect a first-request delay.

## 1. Train locally

From the repository root:

    pip install -r major_project/requirements.txt
    python major_project/train_bge_anc.py

Or run major_project/BGE_Base_ANC_Final_Local.ipynb from the major_project folder. Both entry points import the shared standalone estimator from major_project/model_runtime/anc_model.py. They do not import the FastAPI backend.

Training creates files under major_project/modelbert/:
- BGE_Base_Embeddings_<Target>_<Algorithm>_model.pkl
- labels_<Target>.npy
- evaluation_metrics.json

Retrain after changing the estimator or feature pipeline. Do not reuse older joblib artifacts made when ANC was defined inside a notebook cell as __main__.

## 2. Deploy the API as a Docker service

Use the repository root as the Docker build context and backend/Dockerfile as the Dockerfile path. The Dockerfile copies the backend and shared model runtime.

Configure these API environment variables:
- APP_ENV=production
- DATABASE_URL=<managed PostgreSQL connection string>
- JWT_SECRET_KEY=<random secret of at least 32 characters>
- INITIAL_ADMIN_EMAIL=<admin email>
- INITIAL_ADMIN_USERNAME=<admin username>
- INITIAL_ADMIN_PASSWORD=<strong password of at least 12 characters>
- COOKIE_SECURE=true
- COOKIE_SAMESITE=lax (Vercel's rewrite proxy keeps browser requests same-origin)
- CORS_ORIGINS=https://<your-vercel-domain>
- MODEL_ARTIFACT_ROOT=/app/model-artifacts
- UPLOAD_ROOT=/app/var/uploads

Run Alembic migrations before serving traffic:

    alembic upgrade head

After migrations, the API startup creates the first active administrator from INITIAL_ADMIN_EMAIL, INITIAL_ADMIN_USERNAME, and INITIAL_ADMIN_PASSWORD if no administrator exists yet. Use a unique, strong password and keep these values private.

The API expects model files at /app/model-artifacts/major_project/modelbert/. Upload the model .pkl files and corresponding labels_*.npy files for each model you want enabled. Use a private persistent disk or object-storage sync. These files are not committed to Git.

Health check: /health. Production API docs are disabled by default.

## 3. Deploy the frontend to Vercel

1. Import this GitHub repository into Vercel.
2. Set Root Directory to frontend.
3. Build command: npm run build.
4. Output directory: dist.
5. Set VITE_API_BASE_URL=/api/v1.
6. Replace YOUR-BACKEND.onrender.com in frontend/vercel.json with the actual API hostname and redeploy.

The Vercel rewrite proxies /api/v1/* to the API. The browser uses same-origin requests, which keeps the secure session cookies working. The catch-all rewrite supports React Router deep links.

For local frontend development, create frontend/.env.local:

    VITE_API_BASE_URL=http://localhost:8000/api/v1

## 4. Local development

Copy backend/.env.example to backend/.env, configure the database and secrets, and set POSTGRES_PASSWORD. Then:

    docker compose up --build
    cd frontend
    npm install
    npm run dev

## Deployment checks

- A catalog entry remains unavailable until its model artifact and label mapping exist.
- Notebook and API must use the same model_runtime.anc_model class and same BGE/query-structure feature order.
- Execution_Success has very few negative examples. Review balanced accuracy, macro-F1, per-class recall, and confusion matrix alongside accuracy.
- Never expose model artifacts or admin credentials in the frontend bundle.
