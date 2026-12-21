import { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { useNavigate } from 'react-router-dom';
import AppShell from './components/AppShell';
import { currentUser, getAccessToken, getHealth, getModels, login, logout, predict } from './api/client';
import DashboardPage from './pages/DashboardPage';
import PredictionPage from './pages/PredictionPage';
import AboutPage from './pages/AboutPage';
import SessionReviewPage from './pages/SessionReviewPage';
import { AnalyticsPage, BatchPage, CohortsPage, HistoryPage, LoginPage, ModelPerformancePage, NewAssessmentPage, SettingsPage, StudentsPage } from './pages/PlatformPages';

function Workspace() {
  const navigate = useNavigate();
  const guestModeKey = 'sai_guest_mode';
  const [health, setHealth] = useState('loading');
  const [models, setModels] = useState(null);
  const [modelLoading, setModelLoading] = useState(true);
  const [modelError, setModelError] = useState('');
  const [sessionAssessments, setSessionAssessments] = useState([]);
  const [user, setUser] = useState(() => window.sessionStorage.getItem(guestModeKey) === 'true' ? { username: 'Teacher guest', role: 'guest' } : null);
  const [authLoading, setAuthLoading] = useState(Boolean(getAccessToken()));

  const loadModelMetadata = useCallback(async () => {
    const [healthResult, modelResult] = await Promise.allSettled([getHealth(), getModels()]);
    if (healthResult.status === 'fulfilled' && healthResult.value.models_loaded) setHealth('online');
    else setHealth('offline');
    if (modelResult.status === 'fulfilled') setModels(modelResult.value.models);
    else {
      setModels(null);
      setModelError(modelResult.reason?.message || 'Could not load model metadata.');
    }
    setModelLoading(false);
  }, []);

  const refreshModels = useCallback(() => {
    setModelLoading(true);
    setModelError('');
    void loadModelMetadata();
  }, [loadModelMetadata]);

  const runPrediction = useCallback(async (scenario, payload) => {
    const result = await predict(scenario, payload);
    const predictedAt = new Date().toISOString();
    const assessment = {
      id: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      predicted_at: predictedAt,
      result: { ...result, predicted_at: predictedAt },
    };
    setSessionAssessments((current) => [assessment, ...current]);
    return assessment.result;
  }, []);

  // Fetch the API's live health and fitted feature metadata once at startup.
  // The async function updates state after its network requests resolve.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => { void loadModelMetadata(); }, [loadModelMetadata]);
  useEffect(() => {
    if (window.sessionStorage.getItem(guestModeKey) === 'true') return;
    if (!getAccessToken()) return;
    currentUser().then(setUser).catch(() => { setUser(null); }).finally(() => setAuthLoading(false));
  }, []);

  const enterGuestMode = () => {
    window.sessionStorage.setItem(guestModeKey, 'true');
    setUser({ username: 'Teacher guest', role: 'guest' });
    navigate('/predict/admission');
  };
  const leaveGuestMode = () => {
    window.sessionStorage.removeItem(guestModeKey);
    setUser(null);
    navigate('/login');
  };
  const outletContext = { models, modelLoading, modelError, apiState: health, refreshModels, runPrediction, sessionAssessments, user };
  return (
    <Routes>
      <Route path="/login" element={user ? <Navigate to={user.role === 'guest' ? '/predict/admission' : '/'} replace /> : <LoginPage apiState={health} onGuest={enterGuestMode} onLogin={async (username, password) => { const account = await login(username, password); window.sessionStorage.removeItem(guestModeKey); setUser(account); }} />} />
      <Route element={user ? <AppShell apiState={health} outletContext={outletContext} onLogout={async () => { try { if (user.role !== 'guest') await logout(); } finally { if (user.role === 'guest') leaveGuestMode(); else setUser(null); } }} /> : authLoading ? <div className="state-panel">Checking signed-in session…</div> : <Navigate to="/login" replace />}>
        <Route path="/" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <DashboardPage />} />
        <Route path="/students" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <StudentsPage />} />
        <Route path="/assessment/new" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <NewAssessmentPage />} />
        <Route path="/predict/admission" element={<PredictionPage scenario="admission" />} />
        <Route path="/predict/first-semester" element={<PredictionPage scenario="first_semester" />} />
        <Route path="/batch" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <BatchPage />} />
        <Route path="/cohorts" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <CohortsPage />} />
        <Route path="/history" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <HistoryPage />} />
        <Route path="/analytics" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <AnalyticsPage />} />
        <Route path="/models" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <ModelPerformancePage />} />
        <Route path="/settings" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <SettingsPage />} />
        <Route path="/review/:assessmentId" element={user?.role === 'guest' ? <Navigate to="/predict/admission" replace /> : <SessionReviewPage />} />
        <Route path="/about" element={<AboutPage />} />
      </Route>
      <Route path="*" element={<Navigate to={user ? (user.role === 'guest' ? '/predict/admission' : '/') : '/login'} replace />} />
    </Routes>
  );
}

export default function App() {
  return <BrowserRouter><Workspace /></BrowserRouter>;
}
