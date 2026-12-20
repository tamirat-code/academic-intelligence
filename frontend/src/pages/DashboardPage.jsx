import { ArrowDownRight, ArrowRight, BookOpenText, Clock3, Layers3, ShieldAlert, Sparkles } from 'lucide-react';
import { Link } from 'react-router-dom';
import MetricComparison from '../components/MetricComparison';

const pathways = [
  {
    to: '/predict/admission',
    mark: '01',
    title: 'Admission-time prediction',
    description: 'Explore a three-class prediction from the admission-time feature set.',
    features: '24 input features',
    model: 'Tuned Random Forest',
    icon: Clock3,
    tone: 'pathway-navy',
  },
  {
    to: '/predict/first-semester',
    mark: '02',
    title: 'First-semester prediction',
    description: 'Add first-semester academic measures to the same admission profile.',
    features: '30 input features',
    model: 'Tuned Logistic Regression',
    icon: Layers3,
    tone: 'pathway-teal',
  },
];

export default function DashboardPage() {
  return (
    <div className="page-content">
      <div className="page-topline"><span>RESEARCH WORKSPACE</span><span className="topline-rule" /><span>UCI DATASET 697</span></div>
      <section className="hero-section">
        <div className="hero-copy">
          <div className="eyebrow-row"><span className="eyebrow-mark" /> ACADEMIC OUTCOMES, CONSIDERED EARLY</div>
          <h1>See the signal.<br /><em>Support the student.</em></h1>
          <p className="hero-description">Explore two research prediction scenarios for student academic outcomes, with the evidence and limitations kept in view.</p>
          <div className="hero-actions"><Link className="button button-primary" to="/predict/admission">Explore a prediction <ArrowRight size={16} /></Link><Link className="button button-text" to="/about">Review the methodology <ArrowDownRight size={16} /></Link></div>
          <div className="hero-note"><ShieldAlert size={16} /><span>Research outputs only · Human review required</span></div>
        </div>
        <div className="hero-visual" aria-label="Illustration of signals being reviewed across two academic time points">
          <div className="visual-topline"><span>CONCEPTUAL MODEL LENS</span><span>01 / 02</span></div>
          <div className="signal-graphic" aria-hidden="true">
            <div className="signal-axis signal-axis-x" /><div className="signal-axis signal-axis-y" />
            <div className="signal-grid-line line-one" /><div className="signal-grid-line line-two" /><div className="signal-grid-line line-three" />
            <svg viewBox="0 0 360 220" className="signal-path" fill="none"><path d="M15 174 C58 163 69 144 104 149 S148 165 177 128 S218 111 239 117 S274 89 301 79 S328 53 347 42" stroke="currentColor" strokeWidth="2.5" /></svg>
            <span className="signal-point point-admission" /><span className="signal-point point-semester" /><span className="signal-point point-outcome" />
            <span className="visual-label label-admission">ADMISSION</span><span className="visual-label label-semester">FIRST SEMESTER</span><span className="visual-label label-outcome">OUTCOME</span>
          </div>
          <div className="visual-caption"><span>Earlier context</span><span>Academic progress</span><span>Model output</span></div>
          <div className="visual-annotation"><Sparkles size={14} /> Predictive association, not causation</div>
        </div>
      </section>

      <section className="pathway-section" aria-labelledby="pathway-title">
        <div className="section-heading-row pathway-heading"><div><p className="eyebrow">CHOOSE A PREDICTION WINDOW</p><h2 id="pathway-title">Two points in the student journey</h2></div><Link to="/about" className="inline-link">Why two scenarios? <ArrowRight size={15} /></Link></div>
        <div className="pathway-grid">
          {pathways.map(({ to, mark, title, description, features, model, icon: Icon, tone }) => (
            <Link className={`pathway-card ${tone}`} to={to} key={to}>
              <div className="pathway-top"><span className="pathway-mark">{mark}</span><span className="pathway-icon"><Icon size={19} strokeWidth={1.7} /></span></div>
              <h3>{title}</h3><p>{description}</p>
              <div className="pathway-meta"><span>{features}</span><span>{model}</span></div>
              <span className="pathway-link">Open scenario <ArrowRight size={15} /></span>
            </Link>
          ))}
        </div>
      </section>

      <MetricComparison />

      <section className="workflow-panel" aria-labelledby="workflow-title">
        <div className="section-heading-row"><div><p className="eyebrow">HOW THE RESEARCH WORKS</p><h2 id="workflow-title">A measured path from data to output</h2></div><Link to="/about" className="inline-link">Full methodology <ArrowRight size={15} /></Link></div>
        <div className="workflow-steps">
          {[['01', 'Dataset', 'UCI student outcome records'], ['02', 'Preprocessing', 'Fold-fitted sklearn pipeline'], ['03', 'Selected model', 'Saved Phase 3 classifier'], ['04', 'Prediction', 'Research classification output']].map(([number, title, text], index) => (
            <div className="workflow-step" key={number}><span className="workflow-number">{number}</span><div><h3>{title}</h3><p>{text}</p></div>{index < 3 && <span className="workflow-connector" aria-hidden="true" />}</div>
          ))}
        </div>
      </section>

      <div className="dashboard-disclaimer"><BookOpenText size={17} /><p><strong>Interpret with care.</strong> These models are research candidates, not production-ready systems. They do not confirm a student's future outcome and should never drive automatic punitive decisions.</p></div>
      <footer className="page-footer"><span>Student Academic Intelligence</span><span>Research interface · No student records are saved by this frontend</span></footer>
    </div>
  );
}
