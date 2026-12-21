const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const TOKEN_KEY = 'sai_session_token';

export function getAccessToken() { return window.localStorage.getItem(TOKEN_KEY); }
export function setAccessToken(token) {
  if (token) window.localStorage.setItem(TOKEN_KEY, token);
  else window.localStorage.removeItem(TOKEN_KEY);
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: { Accept: 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}) },
      ...(getAccessToken() ? { headers: { Accept: 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}), Authorization: `Bearer ${getAccessToken()}` } } : {}),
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

export async function login(username, password) {
  const session = await request('/api/v1/auth/login', { method: 'POST', body: JSON.stringify({ username, password }) });
  setAccessToken(session.access_token);
  return session.user;
}

export async function logout() {
  try { await request('/api/v1/auth/logout', { method: 'POST' }); } finally { setAccessToken(null); }
}

export function currentUser() { return request('/api/v1/auth/me'); }
export function createStudent(payload) { return request('/api/v1/students', { method: 'POST', body: JSON.stringify(payload) }); }
export function updateStudent(id, payload) { return request(`/api/v1/students/${id}`, { method: 'PUT', body: JSON.stringify(payload) }); }
export function getStudents(params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value !== '' && value != null));
  return request(`/api/v1/students${query.size ? `?${query}` : ''}`);
}
export function getStudentAssessments(id) { return request(`/api/v1/students/${id}/assessments`); }
export function createAssessment(id, payload) { return request(`/api/v1/students/${id}/assessments`, { method: 'POST', body: JSON.stringify(payload) }); }
export function getCohorts() { return request('/api/v1/cohorts'); }
export function createCohort(payload) { return request('/api/v1/cohorts', { method: 'POST', body: JSON.stringify(payload) }); }
export function getAssessments(params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value !== '' && value != null));
  return request(`/api/v1/assessments${query.size ? `?${query}` : ''}`);
}
export function addAssessmentNote(id, body) { return request(`/api/v1/assessments/${id}/notes`, { method: 'POST', body: JSON.stringify({ body }) }); }
export function getAnalytics(cohortId) { return request(`/api/v1/analytics${cohortId ? `?cohort_id=${cohortId}` : ''}`); }
export function getWorkspaceSummary() { return request('/api/v1/workspace-summary'); }
export function createAdvisor(payload) { return request('/api/v1/auth/users', { method: 'POST', body: JSON.stringify(payload) }); }
export async function downloadAssessmentExport() {
  const response = await fetch(`${API_BASE_URL}/api/v1/assessments/export.csv`, { headers: { Authorization: `Bearer ${getAccessToken()}` } });
  if (!response.ok) throw new Error(`Export failed (${response.status}).`);
  return response.blob();
}

