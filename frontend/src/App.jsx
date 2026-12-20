import { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import AppShell from './components/AppShell';
import { getHealth, getModels, predict } from './api/client';
import DashboardPage from './pages/DashboardPage';
import PredictionPage from './pages/PredictionPage';
import AboutPage from './pages/AboutPage';
import SessionReviewPage from './pages/SessionReviewPage';

function Workspace() {
  const [health, setHealth] = useState('loading');
  const [models, setModels] = useState(null);
  const [modelLoading, setModelLoading] = useState(true);
  const [modelError, setModelError] = useState('');
  const [sessionAssessments, setSessionAssessments] = useState([]);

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

  const outletContext = { models, modelLoading, modelError, apiState: health, refreshModels, runPrediction, sessionAssessments };
  return (
    <Routes>
      <Route element={<AppShell apiState={health} outletContext={outletContext} />}>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/predict/admission" element={<PredictionPage scenario="admission" />} />
        <Route path="/predict/first-semester" element={<PredictionPage scenario="first_semester" />} />
        <Route path="/review/:assessmentId" element={<SessionReviewPage />} />
        <Route path="/about" element={<AboutPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return <BrowserRouter><Workspace /></BrowserRouter>;
}
