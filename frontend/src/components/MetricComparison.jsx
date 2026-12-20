const scenarios = [
  {
    key: 'admission',
    label: 'Admission-time',
    model: 'Tuned Random Forest',
    cv: 0.5837,
    cvSd: 0.0145,
    test: 0.5544,
    gap: 0.2467,
  },
  {
    key: 'first_semester',
    label: 'First semester',
    model: 'Tuned Logistic Regression',
    cv: 0.6810,
    cvSd: 0.0191,
    test: 0.6590,
    gap: 0.0515,
  },
];

function ScoreBar({ label, value, secondary, kind }) {
  return (
    <div className={`score-line score-line-${kind}`}>
      <div className="score-copy"><span>{label}</span><strong>{value.toFixed(4)}</strong></div>
      <div className="score-track" role="img" aria-label={`${label} ${value.toFixed(4)}`}>
        <span className="score-fill" style={{ width: `${(value / 0.8) * 100}%` }} />
        {secondary && <span className="score-range" style={{ left: `${((value - secondary) / 0.8) * 100}%`, width: `${((secondary * 2) / 0.8) * 100}%` }} />}
      </div>
    </div>
  );
}

export default function MetricComparison() {
  return (
    <section className="comparison-panel" aria-labelledby="comparison-title">
      <div className="section-heading-row">
        <div><p className="eyebrow">SAVED EXPERIMENTS</p><h2 id="comparison-title">A later signal improves class balance</h2></div>
        <span className="data-tag"><span className="tag-dot" /> UCI dataset 697</span>
      </div>
      <p className="section-intro">Macro F1 is reported from training cross-validation and the previously used held-out split. These are research estimates, not real-world guarantees.</p>
      <div className="comparison-grid">
        {scenarios.map((scenario) => (
          <article className="comparison-card" key={scenario.key}>
            <div className="comparison-card-head"><div><span className="scenario-index">0{scenario.key === 'admission' ? '1' : '2'}</span><h3>{scenario.label}</h3></div><span className="model-chip">{scenario.model}</span></div>
            <div className="score-legend"><span><i className="legend-cv" /> CV mean</span><span><i className="legend-test" /> Saved test</span></div>
            <ScoreBar kind="cv" label={`CV Macro F1 ± ${scenario.cvSd.toFixed(4)}`} value={scenario.cv} />
            <ScoreBar kind="test" label="Test Macro F1 · saved holdout" value={scenario.test} />
            <div className={`gap-note ${scenario.gap > 0.15 ? 'gap-note-caution' : ''}`}>
              <span>Training–validation gap</span><strong>{scenario.gap.toFixed(4)}</strong>
            </div>
          </article>
        ))}
      </div>
      <p className="comparison-footnote">The admission model's 0.2467 gap is a substantial overfitting warning. Test metrics are shown for context only and were not used to change Phase 3 model selection.</p>
    </section>
  );
}
