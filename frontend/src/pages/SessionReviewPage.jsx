import { Link, useNavigate, useOutletContext, useParams } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import PredictionResult from '../components/PredictionResult';

export default function SessionReviewPage() {
  const { assessmentId } = useParams();
  const navigate = useNavigate();
  const { sessionAssessments = [] } = useOutletContext();
  const assessment = sessionAssessments.find((item) => item.id === assessmentId);

  if (!assessment) {
    return <div className="page-content session-empty">
      <div className="page-topline"><span>SESSION REVIEW</span><span className="topline-rule" /></div>
      <section className="state-panel state-warning" role="status"><div><strong>This result is no longer available in this browser session.</strong><p>Assessment summaries are kept in memory only and clear when the application session ends.</p><Link className="button button-secondary" to="/">Return to dashboard</Link></div></section>
    </div>;
  }

  return <div className="page-content session-review-page">
    <div className="page-topline"><span>SESSION REVIEW</span><span className="topline-rule" /><button className="back-link button-link" type="button" onClick={() => navigate('/') }><ArrowLeft size={14} /> Dashboard</button></div>
    <PredictionResult
      result={assessment.result}
      scenarioLabel={assessment.result.scenario === 'admission' ? 'Admission-stage assessment' : 'First-semester review'}
      onReset={() => navigate(assessment.result.scenario === 'admission' ? '/predict/admission' : '/predict/first-semester')}
      onDashboard={() => navigate('/')}
    />
  </div>;
}
