# Research frontend

The frontend is a React, Vite, and Tailwind CSS application in `frontend/`. It provides the project overview, separate admission and first-semester prediction forms, and a methodology page. Prediction requests go directly to the existing FastAPI service. The app does not persist entered student information.

## Run locally

Start the API from the repository root using the instructions in [api_backend.md](api_backend.md). In a second terminal:

```bash
cd frontend
npm ci
cp .env.example .env
npm run dev
```

The default API URL is `http://127.0.0.1:8000`. Set `VITE_API_BASE_URL` in `frontend/.env` if the API is hosted elsewhere. Configure the API's `CORS_ALLOWED_ORIGINS` to include the Vite development origin (normally `http://localhost:5173`).

## Pages and behavior

- `/` shows the two research scenarios and saved Macro F1 comparisons.
- `/predict/admission` collects the 24 admission-time features.
- `/predict/first-semester` collects the same fields plus the six first-semester features.
- `/about` describes the dataset and evaluation methodology.

Category dropdown codes are obtained from `GET /api/v1/models` and come from each fitted pipeline's one-hot encoder. Since the project does not provide human-readable category labels in the API, the UI labels these values as codes. Form submissions validate required values, numeric types, integer counts, and agreement between the UI and model feature metadata. API errors do not clear entered values. No second-semester features are included.

Responses show the predicted outcome and, when returned by the API, the pipeline's uncalibrated class probability outputs. The frontend identifies these as research outputs and warns against automated punitive or high-stakes use.

## Checks

```bash
npm run test
npm run lint
npm run build
```

Tests use synthetic model metadata and responses. They cover field definitions, API request/error handling, form validation, submission/loading, and preservation of inputs after API errors. They do not retrain models or evaluate on the held-out test set.

## Limitations

The code values have no descriptive labels, the returned class probabilities are uncalibrated, and these models are research candidates rather than production services. The frontend does not authenticate users, store submissions, or make consequential decisions. See [limitations_and_future_work.md](limitations_and_future_work.md) and [api_backend.md](api_backend.md).
