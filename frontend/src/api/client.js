const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { Accept: 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}) },
      ...options,
    });
  } catch {
    throw new Error('The research API is unavailable. Check that the local FastAPI service is running.');
  }

  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail = payload?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => `${item.loc?.slice(1).join('.') || 'Input'}: ${item.msg}`).join(' ')
      : typeof detail === 'string' ? detail : `Request failed (${response.status}).`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

export function getHealth() {
  return request('/health');
}

export function getModels() {
  return request('/api/v1/models');
}

export function predict(scenario, values) {
  const path = scenario === 'admission'
    ? '/api/v1/predict/admission'
    : '/api/v1/predict/first-semester';
  return request(`${path}?include_probabilities=true`, {
    method: 'POST',
    body: JSON.stringify(values),
  });
}

