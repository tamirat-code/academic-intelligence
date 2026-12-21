import { useEffect, useState } from 'react';
import { ArrowDownRight, ArrowRight, BookOpenText, Clock3, Layers3, ShieldAlert, Sparkles } from 'lucide-react';
import { Link, useOutletContext } from 'react-router-dom';
import MetricComparison from '../components/MetricComparison';
import { getAnalytics, getWorkspaceSummary } from '../api/client';

const outcomeTone = { Dropout: 'session-dropout', Enrolled: 'session-enrolled', Graduate: 'session-graduate' };

const pathways = [
  {
    to: '/predict/admission',
    mark: '01',
    title: 'Admission-stage assessment',
    description: 'Explore predicted academic outcomes using information available at admission.',
    timing: 'Use at initial enrollment, before first-semester measures are available.',
    features: '24 input features',
    model: 'Tuned Random Forest',
    icon: Clock3,
    tone: 'pathway-navy',
  },
  {
    to: '/predict/first-semester',
    mark: '02',
    title: 'First-semester review',
    description: 'Add first-semester academic measures to the admission profile.',
    timing: 'Use after first-semester measures are recorded and before a human support review.',
    features: '30 input features',
    model: 'Tuned Logistic Regression',
    icon: Layers3,
    tone: 'pathway-teal',
  },
];

export default function DashboardPage() {
  const { sessionAssessments = [], user } = useOutletContext();
  const [summary, setSummary] = useState(null);
  useEffect(() => {
    if (!user) return;
    const loader = user.role === 'administrator' ? getAnalytics() : getWorkspaceSummary();
    loader.then(setSummary).catch(() => setSummary(null));
  }, [user]);
  return (
    <div className="page-content">
      <div className="page-topline"><span>RESEARCH WORKSPACE</span><span className="topline-rule" /><span>UCI DATASET 697</span></div>
      <section className="hero-section">
        <div className="hero-copy">
          <div className="eyebrow-row"><span className="eyebrow-mark" /> ACADEMIC SUPPORT DECISION ASSISTANT</div>
          <h1>Make informed academic<br /><em>support assessments.</em></h1>
          <p className="hero-description">Explore student academic profiles through two prediction windows and review the results with appropriate human oversight.</p>
          <div className="hero-actions"><Link className="button button-primary" to="/students">Manage student profiles <ArrowRight size={16} /></Link><Link className="button button-text" to="/assessment/new">Create assessment <ArrowDownRight size={16} /></Link></div>
          <div className="hero-note"><ShieldAlert size={16} /><span>Research prototype · Independent human assessment required</span></div>
        </div>
        <div className="hero-visual" aria-label="Illustration of signals being reviewed across two academic time points">
          <div className="visual-topline"><span>ILLUSTRATIVE WORKFLOW · NOT DATA</span><span>01 / 04</span></div>
          <div className="signal-graphic" aria-hidden="true">
            <div className="signal-axis signal-axis-x" /><div className="signal-axis signal-axis-y" />
            <div className="signal-grid-line line-one" /><div className="signal-grid-line line-two" /><div className="signal-grid-line line-three" />
            <svg viewBox="0 0 360 220" className="signal-path" fill="none"><path d="M15 174 C58 163 69 144 104 149 S148 165 177 128 S218 111 239 117 S274 89 301 79 S328 53 347 42" stroke="currentColor" strokeWidth="2.5" /></svg>
            <span className="signal-point point-admission" /><span className="signal-point point-semester" /><span className="signal-point point-outcome" />
            <span className="visual-label label-admission">PROFILE</span><span className="visual-label label-semester">PREDICTION</span><span className="visual-label label-outcome">REVIEW</span>
          </div>
          <div className="visual-caption"><span>Student profile</span><span>Model output</span><span>Advisor review</span></div>
          <div className="visual-annotation"><Sparkles size={14} /> Human judgment stays central</div>
        </div>
      </section>

      <section className="metric-grid dashboard-metrics" aria-label="Workspace record counts"><article className="metric-card"><span>Student profiles</span><strong>{summary?.total_students ?? '—'}</strong></article><article className="metric-card"><span>Saved assessments</span><strong>{summary?.assessment_count ?? '—'}</strong></article>{user?.role === 'administrator' && Object.entries(summary?.prediction_distribution || {}).map(([label, count]) => <article className="metric-card" key={label}><span>Predicted {label}</span><strong>{count}</strong></article>)}</section>

      {sessionAssessments.length > 0 && <section className="session-panel" aria-labelledby="session-title">
        <div className="section-heading-row"><div><p className="eyebrow">CURRENT BROWSER SESSION</p><h2 id="session-title">Recent assessment results</h2></div><span className="session-privacy">Not saved after this session</span></div>
        <p className="section-intro">Only result summaries are kept in memory here. Submitted feature values are not retained.</p>
        <div className="session-list">{sessionAssessments.map(({ id, result, predicted_at }) => <article className="session-row" key={id}>
          <span className={`session-outcome ${outcomeTone[result.predicted_class] || ''}`}>{result.predicted_class}</span>
          <div className="session-copy"><strong>{result.scenario === 'admission' ? 'Admission-stage assessment' : 'First-semester review'}</strong><span>{new Date(predicted_at).toLocaleString()} · {result.model_name}</span></div>
          <Link className="inline-link" to={`/review/${id}`}>Review result <ArrowRight size={14} /></Link>
        </article>)}</div>
      </section>}

      <section className="pathway-section" aria-labelledby="pathway-title">
        <div className="section-heading-row pathway-heading"><div><p className="eyebrow">CHOOSE AN ASSESSMENT WINDOW</p><h2 id="pathway-title">Start with available information</h2></div><Link to="/about" className="inline-link">About these scenarios <ArrowRight size={15} /></Link></div>
        <div className="pathway-grid">
          {pathways.map(({ to, mark, title, description, timing, features, model, icon: Icon, tone }) => (
            <Link className={`pathway-card ${tone}`} to={to} key={to}>
              <div className="pathway-top"><span className="pathway-mark">{mark}</span><span className="pathway-icon"><Icon size={19} strokeWidth={1.7} /></span></div>
              <h3>{title}</h3><p>{description}</p>
              <p className="pathway-timing"><strong>When to use:</strong> {timing}</p>
              <div className="pathway-meta"><span>{features}</span><span>{model}</span></div>
              <span className="pathway-link">Open scenario <ArrowRight size={15} /></span>
            </Link>
          ))}
        </div>
      </section>

      <section className="workflow-panel" aria-labelledby="workflow-title">
        <div className="section-heading-row"><div><p className="eyebrow">ASSESSMENT WORKFLOW</p><h2 id="workflow-title">Profile, prediction, review, assessment</h2></div></div>
        <div className="workflow-steps">
          {[['01', 'Student profile', 'Use verified, relevant information'], ['02', 'Prediction', 'Explore the saved model output'], ['03', 'Result review', 'Read the class and limitations'], ['04', 'Human assessment', 'Make an independent support assessment']].map(([number, title, text], index) => (
            <div className="workflow-step" key={number}><span className="workflow-number">{number}</span><div><h3>{title}</h3><p>{text}</p></div>{index < 3 && <span className="workflow-connector" aria-hidden="true" />}</div>
          ))}
        </div>
      </section>

      <details className="research-details"><summary><div><p className="eyebrow">RESEARCH EVIDENCE</p><strong>Model performance and methodology</strong><span>Verified saved results · UCI dataset 697</span></div><span className="research-expand">View details</span></summary><div className="research-details-body"><MetricComparison /><div className="research-links"><span>Explore the dataset, evaluation process, model validation, and explainability notes.</span><Link className="inline-link" to="/about">Open methodology <ArrowRight size={15} /></Link></div></div></details>

      <div className="dashboard-disclaimer"><BookOpenText size={17} /><p><strong>Research prototype, not an operational risk system.</strong> These models are not independently validated for advising. Do not use model output as a student-risk determination or as the basis for automated decisions.</p></div>
      <footer className="page-footer"><span>Student Academic Intelligence</span><span>Research prototype · Student records are stored in the local SQLite workspace</span></footer>
    </div>
  );
}
