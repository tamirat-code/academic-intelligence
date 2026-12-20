import { ArrowRight, BookOpenCheck, GitBranch, ShieldCheck } from 'lucide-react';
import { Link } from 'react-router-dom';

const methodology = [
  { step: '01', title: 'Source records', detail: 'UCI Predict Students’ Dropout and Academic Success dataset 697; 4,424 records and three target classes.' },
  { step: '02', title: 'Leakage-aware pipeline', detail: 'Categorical imputation and one-hot encoding plus numeric imputation and scaling remain inside each sklearn pipeline.' },
  { step: '03', title: 'Training-only selection', detail: 'Stratified five-fold CV and Macro F1-led tuning informed Phase 3 selection. The held-out split was not used to select models.' },
  { step: '04', title: 'Human interpretation', detail: 'Saved model outputs and uncalibrated probabilities need context, external validation, and human review.' },
];

export default function AboutPage() {
  return (
    <div className="page-content about-page">
      <div className="page-topline"><span>PROJECT NOTES</span><span className="topline-rule" /><span>PHASES 1–8</span></div>
      <header className="about-hero"><p className="eyebrow">ABOUT THE RESEARCH</p><h1>Predictive signals.<br /><em>Responsible interpretation.</em></h1><p>This interface presents a university research project on student academic outcomes. It is built to make the prediction scenarios and their limits visible together.</p></header>

      <section className="about-section" aria-labelledby="two-windows"><div className="about-section-intro"><span className="section-icon"><GitBranch size={19} /></span><div><p className="eyebrow">TWO SCENARIOS</p><h2 id="two-windows">Different timing, different inputs</h2></div></div>
        <div className="scenario-detail-grid">
          <article className="scenario-detail"><span className="scenario-detail-tag">01 / ADMISSION</span><h3>Admission-time prediction</h3><p>Uses 24 admission-time features with the selected tuned Random Forest. It is the earlier prediction window and has a larger training-validation gap.</p><div className="scenario-detail-metric"><strong>0.5837</strong><span>CV Macro F1 mean</span><strong>0.5544</strong><span>Saved test Macro F1</span></div></article>
          <article className="scenario-detail"><span className="scenario-detail-tag">02 / FIRST SEMESTER</span><h3>First-semester prediction</h3><p>Uses the same admission profile plus six first-semester measures with the selected tuned Logistic Regression.</p><div className="scenario-detail-metric"><strong>0.6810</strong><span>CV Macro F1 mean</span><strong>0.6590</strong><span>Saved test Macro F1</span></div></article>
        </div>
      </section>

      <section className="about-section" aria-labelledby="workflow-method"><div className="about-section-intro"><span className="section-icon"><BookOpenCheck size={19} /></span><div><p className="eyebrow">METHODOLOGY</p><h2 id="workflow-method">From a fixed split to a saved model</h2></div></div>
        <div className="method-list">{methodology.map((item) => <article className="method-row" key={item.step}><span>{item.step}</span><h3>{item.title}</h3><p>{item.detail}</p></article>)}</div>
      </section>

      <section className="class-note"><div className="class-note-icon"><ShieldCheck size={20} /></div><div><p className="eyebrow">MODEL LIMITS</p><h2>Enrolled is the hardest class to recognize.</h2><p>On the saved test evaluation, Enrolled recall was 0.4340 for admission and 0.5597 for first semester. Admission’s train-validation Macro F1 gap was 0.2467. These are research metrics from one split, not real-world guarantees. Neither model is production-ready.</p></div></section>
      <div className="about-links"><Link to="/predict/admission" className="button button-primary">Explore admission scenario <ArrowRight size={16} /></Link><Link to="/predict/first-semester" className="button button-secondary">Explore first semester <ArrowRight size={16} /></Link></div>
      <footer className="page-footer"><span>Dataset: UCI Machine Learning Repository, dataset 697</span><span>Human review required</span></footer>
    </div>
  );
}
