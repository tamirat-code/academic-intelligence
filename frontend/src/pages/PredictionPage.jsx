import { useNavigate, useOutletContext } from 'react-router-dom';
import { ArrowLeft, CircleHelp, LoaderCircle, ShieldAlert } from 'lucide-react';
import { Link } from 'react-router-dom';
import PredictionForm from '../components/PredictionForm';
import { FORM_CONFIG } from '../config/formFields';

export default function PredictionPage({ scenario }) {
  const { models, modelLoading, modelError, apiState, refreshModels, runPrediction, user } = useOutletContext();
  const navigate = useNavigate();
  const config = FORM_CONFIG[scenario];
  const metadata = models?.find((item) => item.scenario === scenario);

  return (
    <div className="page-content prediction-page">
      <div className="page-topline"><span>PREDICTION WORKSPACE</span><span className="topline-rule" /><Link to="/" className="back-link"><ArrowLeft size={14} /> Overview</Link></div>
      <div className="prediction-heading">
        <div><p className="eyebrow">{scenario === 'admission' ? 'EARLIEST PREDICTION WINDOW' : 'AFTER FIRST-SEMESTER MEASURES'}</p><h1>{config.title}</h1><p>{config.description}</p></div>
        <div className="prediction-model-badge"><span className="model-badge-label">SELECTED MODEL</span><strong>{config.modelName}</strong><span>{config.fields.length} required features</span></div>
      </div>
      <div className="prediction-disclaimer"><ShieldAlert size={18} /><p><strong>Research use only.</strong> This result is a model classification, not a confirmed outcome or individual risk diagnosis. Use human review; never use it for automatic punitive decisions.</p></div>
      <div className="form-layout">
        <div className="form-card">
          {modelLoading ? (
            <div className="state-panel state-loading" role="status"><LoaderCircle className="spin" size={19} /><div><strong>Checking model schema</strong><p>Loading the trained category codes and feature list from the API.</p></div></div>
          ) : modelError || !metadata ? (
            <div className="form-unavailable" role="alert"><div className="unavailable-icon"><CircleHelp size={22} /></div><h2>Prediction setup unavailable</h2><p>{modelError || `The ${config.title.toLowerCase()} model is not listed by the API.`}</p><button className="button button-secondary" type="button" onClick={refreshModels}>Retry API check</button></div>
          ) : (
            <PredictionForm
              key={scenario}
              scenario={scenario}
              config={config}
              metadata={metadata}
              apiReady={apiState === 'online'}
              onPredict={(payload) => runPrediction(scenario, payload)}
              onDashboard={() => navigate('/')}
            />
          )}
        </div>
        <aside className="form-aside">
          <div className="aside-note"><span className="aside-note-icon"><CircleHelp size={17} /></span><div><h3>About the input codes</h3><p>Dropdown choices are the numeric categories found by the saved model encoder. Their human-readable codebook is not included in this project, so the interface shows the codes without guessing their meaning.</p></div></div>
          <div className="aside-note aside-note-muted"><span className="aside-number">{scenario === 'admission' ? '24' : '30'}</span><div><h3>Required inputs</h3><p>Every feature is required. No values are filled or inferred when you leave a field blank.</p></div></div>
          {scenario === 'first_semester' && <div className="aside-note aside-note-caution"><span className="aside-note-icon"><ShieldAlert size={17} /></span><div><h3>Timing matters</h3><p>Only use semester measurements that are available before the intended student-support decision window.</p></div></div>}
        </aside>
      </div>
      <footer className="page-footer"><span>Inputs are submitted to the configured FastAPI service.</span><span>No form history is retained in this browser session.</span></footer>
    </div>
  );
}
