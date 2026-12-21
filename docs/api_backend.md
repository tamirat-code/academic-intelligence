# FastAPI Backend

## Scope and safeguards

The API exposes the existing fitted Phase 3 pipelines only. It loads them from the repository's trusted local artifacts and never trains, tunes, or fits preprocessing. It does not access the dataset or test split at request time, and it does not store requests. Predictions and probabilities are research outputs; they must not be used for automated punitive, eligibility, or other high-stakes student decisions. Human review is required.

## Install and start

From the repository root, create an environment and install the project dependencies. PostgreSQL must be running, `DATABASE_URL` configured, and Alembic migrations applied before the API starts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-project.txt
```

Start the local development server:

```bash
PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

FastAPI's OpenAPI schema and interactive docs are available at `/openapi.json` and `/docs`. Set CORS origins as a comma-separated environment variable before startup:

```bash
export CORS_ALLOWED_ORIGINS="http://localhost:5173,http://127.0.0.1:5173"
```

The default permits the two Vite development origins (`http://localhost:5173` and `http://127.0.0.1:5173`). CORS credentials are disabled. The frontend uses `VITE_API_BASE_URL` to select its API host; this value is public and must not contain credentials. Start the backend before the frontend so the UI can load model metadata at startup. The workspace uses PostgreSQL through SQLAlchemy ORM sessions; see [database setup](database_setup.md).

## Model loading

At application lifespan startup, the registry checks the artifact's existence and SHA-256, loads each trusted local Joblib file once, and validates pipeline type, classifier type, fitted feature-name order/count, class order, and scikit-learn version. Startup fails with a clear `ModelLoadError` if any check fails. The loader must not be used with user-supplied model files because Joblib deserialization can execute code.

| Scenario | Pipeline artifact | Model | Inputs | SHA-256 |
|---|---|---|---:|---|
| Admission | `results/tuning/admission/models/selected_model.joblib` | Tuned Random Forest | 24 | `3d493ee197552fd848d589676b2d955ff64c206510e9a5ff6cc2c653d06b78d6` |
| First semester | `results/tuning/first_semester/models/selected_model.joblib` | Tuned Logistic Regression | 30 | `628e17bce25945fea80c4edaadc2adea3d8bd9d7ad178ca54aa3742580b44a6e` |

The model artifact ID returned by the API is the first 16 characters of its verified SHA-256. The runtime is pinned to the artifact's recorded scikit-learn 1.10.0 version. Class order is `Dropout`, `Enrolled`, `Graduate`. `GET /api/v1/models` also exposes `categorical_options` directly from each loaded pipeline's fitted one-hot encoder; the frontend uses those values for dropdowns rather than maintaining a separate list.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Readiness status and whether both models loaded |
| `GET /api/v1/models` | Model names, artifact IDs/hashes, feature lists, trained categorical codes, class order, and runtime version |
| `POST /api/v1/predict/admission` | Prediction from exactly the 24 admission-time fields |
| `POST /api/v1/predict/first-semester` | Prediction from exactly the admission fields plus six first-semester fields |

Prediction routes accept `?include_probabilities=false` to omit probabilities. They are included by default and explicitly labeled uncalibrated. The prediction service constructs a one-row DataFrame in the saved pipeline's exact input feature order.

## Input requirements

JSON property names exactly match the original dataset feature names, including capitalization, punctuation, and `Nacionality`. All fields are required. Unknown and extra fields are rejected; second-semester fields are never accepted. Missing values are not filled in by the API.

The 18 categorical inputs are integer-coded values: `Marital status`, `Application mode`, `Application order`, `Course`, `Daytime/evening attendance`, `Previous qualification`, `Nacionality`, `Mother's qualification`, `Father's qualification`, `Mother's occupation`, `Father's occupation`, `Displaced`, `Educational special needs`, `Debtor`, `Tuition fees up to date`, `Gender`, `Scholarship holder`, and `International`. The schema requires integers, not labels such as `"female"` or `"yes"`. Unknown integer category codes retain the fitted pipeline's `OneHotEncoder(handle_unknown="ignore")` behavior; they are not translated into another category.

Admission grades are finite non-negative JSON numbers: `Previous qualification (grade)` and `Admission grade`. `Age at enrollment` is a non-negative integer. `Unemployment rate`, `Inflation rate`, and `GDP` are finite JSON numbers. The first-semester curricular unit counts (`credited`, `enrolled`, `evaluations`, `approved`, and `without evaluations`) are non-negative integers; first-semester `grade` is a finite non-negative number.

The API validates presence, exact names, integer versus numeric types, and finiteness. It does not invent values or claim values are in-distribution; callers must obtain valid, timely features from an authorized source. First-semester input availability must precede any proposed intervention date.

## Request examples

These are synthetic example inputs, not dataset records or prediction results.

Admission:

```bash
curl -X POST 'http://127.0.0.1:8000/api/v1/predict/admission' \
  -H 'Content-Type: application/json' \
  -d '{
    "Marital status": 1,
    "Application mode": 1,
    "Application order": 1,
    "Course": 33,
    "Daytime/evening attendance": 1,
    "Previous qualification": 1,
    "Previous qualification (grade)": 125.0,
    "Nacionality": 1,
    "Mother'"'"'s qualification": 1,
    "Father'"'"'s qualification": 1,
    "Mother'"'"'s occupation": 1,
    "Father'"'"'s occupation": 1,
    "Admission grade": 130.0,
    "Displaced": 0,
    "Educational special needs": 0,
    "Debtor": 0,
    "Tuition fees up to date": 1,
    "Gender": 1,
    "Scholarship holder": 0,
    "Age at enrollment": 20,
    "International": 0,
    "Unemployment rate": 10.8,
    "Inflation rate": 1.4,
    "GDP": 1.7
  }'
```

For first-semester prediction, use the same 24 keys and add these six keys:

```json
{
  "Curricular units 1st sem (credited)": 0,
  "Curricular units 1st sem (enrolled)": 6,
  "Curricular units 1st sem (evaluations)": 6,
  "Curricular units 1st sem (approved)": 5,
  "Curricular units 1st sem (grade)": 13.2,
  "Curricular units 1st sem (without evaluations)": 0
}
```

## Response

Successful prediction response fields are:

```json
{
  "predicted_class": "<Dropout | Enrolled | Graduate>",
  "scenario": "<admission | first_semester>",
  "model_name": "<selected model name>",
  "model_version": "phase3-selected",
  "artifact_id": "<first 16 SHA-256 characters>",
  "class_probabilities": {
    "Dropout": "<uncalibrated model probability>",
    "Enrolled": "<uncalibrated model probability>",
    "Graduate": "<uncalibrated model probability>"
  },
  "probability_note": "These are uncalibrated model probability outputs and must not be interpreted as validated individual risk estimates.",
  "usage_warning": "Research output only. Do not use this prediction for automated punitive, eligibility, or other high-stakes student decisions. Human review is required."
}
```

The angle-bracket values above are schema placeholders, not outputs from an actual prediction. If `include_probabilities=false`, `class_probabilities` and `probability_note` are `null`.

## Errors

- **422 Unprocessable Entity:** missing field, unexpected field, wrong JSON type, or non-finite numeric value. FastAPI returns field locations and validation details. No default/imputation is applied at the API boundary.
- **500 Internal Server Error:** model inference fails after startup; the response does not echo inputs.
- **503 Service Unavailable:** model registry is unavailable.
- **Startup failure:** missing, modified, incompatible, or structurally unexpected local model artifact; the application refuses to start.

The pipeline may ignore a category code it never saw during fitting, as defined by the saved encoder. Callers should avoid relying on this fallback for meaningful classifications.

## Tests

The PostgreSQL-backed tests use a dedicated disposable `TEST_DATABASE_URL` and synthetic payloads. They do not read or predict on held-out rows. Follow [database setup](database_setup.md) to configure PostgreSQL testing:

```bash
TEST_DATABASE_URL="postgresql+psycopg://student_ai:password@localhost:5432/student_academic_intelligence_test" \
ALEMBIC_TEST_DATABASE_URL="postgresql+psycopg://student_ai:password@localhost:5432/student_academic_intelligence_migrations_test" \
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Coverage includes the PostgreSQL role/session workflows, student and cohort constraints, both prediction paths, assessment and note persistence, analytics, exports, model artifact metadata, and Alembic upgrade/downgrade/upgrade. Database-backed tests skip if their PostgreSQL URLs are not configured.

## Known limitations

The selected models are research candidates, not production-ready models. Their validation reflects one institution and a previously used random holdout. Enrolled is difficult to recognize, Admission Random Forest has a large training-validation gap, and the First-Semester model has lower Dropout recall than its baseline. Probability outputs are not calibrated. Fairness, external validation, and prospective operational impact have not been assessed. The workspace adds local authentication and record persistence; it does not provide production deployment hardening or comprehensive security controls.

## Academic workspace extension

The persistent local workspace uses PostgreSQL, SQLAlchemy ORM models, and Alembic migrations. Configure the required `DATABASE_URL`; the application has no SQLite fallback. The database stores account credentials as Argon2 hashes, opaque bearer-session hashes, student reference codes and academic profile JSON, cohorts, prediction assessments, and independent advisor notes.

### First administrator setup

Set a one-time bootstrap secret before starting the API. The initial administrator endpoint is available only while there are no user accounts, and the secret is required:

```bash
export BOOTSTRAP_ADMIN_TOKEN="replace-with-a-long-random-one-time-secret"
export DATABASE_URL="postgresql+psycopg://student_ai:your-local-password@localhost:5432/student_academic_intelligence"
PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Send `POST /api/v1/auth/bootstrap` once with `bootstrap_token`, `username`, and a password of at least 12 characters. Sign in at the React app with the returned account (the setup endpoint returns a bearer session). The administrator can create advisor accounts at `POST /api/v1/auth/users` or from Settings. Advisor role is assigned by this endpoint and cannot be chosen by the caller. `SESSION_TTL_HOURS` defaults to 12.

### Authenticated workspace API

These workspace routes require `Authorization: Bearer <session-token>`:

| Route | Role | Purpose |
|---|---|---|
| `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `GET /api/v1/auth/me` | Account | Sign in, revoke session, inspect current account |
| `GET/POST /api/v1/students`, `GET/PUT /api/v1/students/{id}` | Advisor or administrator | Search, register, and edit reference-only profiles |
| `GET /api/v1/students/{id}/assessments` | Advisor or administrator | View a student’s saved assessment history |
| `POST /api/v1/students/{id}/assessments` | Advisor or administrator | Validate inputs, call the existing fitted model, and save output plus optional independent advisor note |
| `GET /api/v1/assessments`, `GET /api/v1/assessments/{id}`, `POST /api/v1/assessments/{id}/notes` | Advisor or administrator | Search/reopen history and append human notes |
| `GET/POST /api/v1/cohorts` | Advisor or administrator / administrator | View cohorts / create cohorts |
| `GET /api/v1/analytics`, `GET /api/v1/assessments/export.csv` | Administrator | Calculate aggregate counts from saved records and export assessment metadata |

The browser retains its bearer token in local storage. PostgreSQL uses foreign keys, Alembic migrations, indexes, case-insensitive uniqueness, and check constraints. It is intended for local research and is not configured for internet deployment.

Both `POST /api/v1/predict/admission` and `POST /api/v1/predict/first-semester` now require an advisor or administrator bearer session. `GET /health` and `GET /api/v1/models` remain public so the application can check readiness and show the fitted feature schema before sign-in.

The persistent assessment API validates against the same 24/30 feature schemas and calls the already-loaded, SHA-256-verified saved pipeline; it does not retrain, retune, or change the artifacts. Batch CSV predictions run through the existing prediction routes and are not persisted as student assessments.

No model-generated intervention recommendation is created. Predicted outcomes and uncalibrated probability outputs remain separate from staff notes. Department counts are calculated from actual database records; an empty database returns zeros and empty cohorts.

Before real student information is entered, the institution must set its access, privacy, retention, backup, audit, and incident-response policies. This local prototype has no encryption at rest, CSRF protection, rate limiting, account recovery, consent workflow, multi-factor authentication, or production audit controls. Use synthetic or otherwise approved data for coursework demonstrations.

