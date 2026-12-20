import { ArrowLeft, BadgeCheck, RotateCcw } from 'lucide-react';
import { useState } from 'react';

const outcomeStyles = {
  Dropout: { icon: 'D', tone: 'outcome-dropout', description: 'The fitted model assigned this input to the Dropout class.' },
  Enrolled: { icon: 'E', tone: 'outcome-enrolled', description: 'The fitted model assigned this input to the Enrolled class.' },
  Graduate: { icon: 'G', tone: 'outcome-graduate', description: 'The fitted model assigned this input to the Graduate class.' },
};

const reviewItems = [
  'Verify the academic information against an authorized source.',
  'Review academic progress and course engagement in context.',
  'Consider whether a broader student-support assessment is appropriate.',
  "Record an independent advisor assessment outside this prototype.",
];
const scenarioCautions = {
  admission: 'The saved admission model had a substantial training-validation gap of 0.2467 in the project validation report. It needs independent cohort validation before operational use.',
  first_semester: 'Enrolled recognition remained difficult in the project validation report. This model also needs independent cohort validation before operational use.',
};

export default function PredictionResult({ result, onReset, onDashboard, scenarioLabel }) {
  const outcome = outcomeStyles[result.predicted_class] || outcomeStyles.Enrolled;
  const probabilities = result.class_probabilities;
  const [checkedItems, setCheckedItems] = useState([]);
  const predictedAt = result.predicted_at ? new Date(result.predicted_at).toLocaleString() : 'Not provided';

  function toggleReviewItem(item) {
    setCheckedItems((current) => current.includes(item) ? current.filter((value) => value !== item) : [...current, item]);
  }

  return (
    <section className="result-panel" aria-labelledby="result-title" aria-live="polite">
      <div className="result-topline"><span className="result-check"><BadgeCheck size={18} /> Assessment report</span><span className="artifact-pill">Artifact {result.artifact_id}</span></div>
      <div className="result-report-heading"><div><p className="eyebrow">MODEL OUTPUT · HUMAN REVIEW REQUIRED</p><h1>Prediction summary</h1></div><button className="button button-secondary print-button" type="button" onClick={() => window.print()}>Print or save as PDF</button></div>
      <div className="result-main">
        <div className={`outcome-mark ${outcome.tone}`} aria-hidden="true">{outcome.icon}</div>
        <div><p className="eyebrow">MODEL CLASSIFICATION</p><h2 id="result-title">{result.predicted_class}</h2><p>{outcome.description} It is not a confirmed future outcome.</p></div>
      </div>
      <div className="result-meta-grid">
        <div><span>Prediction scenario</span><strong>{scenarioLabel}</strong></div>
        <div><span>Saved model</span><strong>{result.model_name}</strong></div>
        <div><span>Model version</span><strong>{result.model_version}</strong></div>
        <div><span>Generated</span><strong>{predictedAt}</strong></div>
      </div>
      {probabilities && (
        <div className="probability-section">
          <div className="probability-head"><div><p className="eyebrow">MODEL OUTPUT</p><h3>Class probability estimates</h3></div><span className="uncalibrated-pill">Uncalibrated</span></div>
          <p className="result-muted">These are uncalibrated model outputs, not validated individual risk estimates.</p>
          {Object.entries(probabilities).map(([name, value]) => (
            <div className="probability-row" key={name}>
              <div><span>{name}</span><strong>{(value * 100).toFixed(1)}%</strong></div>
              <div className="probability-track" role="img" aria-label={`${name} model output ${(value * 100).toFixed(1)} percent`}><span style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div>
            </div>
          ))}
        </div>
      )}
      <section className="interpretation-panel" aria-labelledby="interpretation-title">
        <p className="eyebrow">INTERPRETATION</p><h3 id="interpretation-title">What this output means</h3>
        <p>For this research project, <strong>{result.predicted_class}</strong> is the outcome class assigned by the saved model to the submitted feature profile. It is not a verified student outcome, a diagnosis, or a statement of certainty.</p>
      </section>
      <aside className="model-caution-panel" aria-label="Model limitations"><strong>Model limitation</strong><p>{scenarioCautions[result.scenario] || 'This model has not been independently validated for operational student support decisions.'}</p></aside>
      <section className="advisor-review-panel" aria-labelledby="advisor-review-title">
        <div className="advisor-review-heading"><div><p className="eyebrow">INDEPENDENT ADVISOR CHECK</p><h3 id="advisor-review-title">Human review checklist</h3></div><span>{checkedItems.length} / {reviewItems.length} reviewed</span></div>
        <p className="advisor-review-note">General review steps only. These are not recommendations generated by the model and are not stored with this result.</p>
        <div className="advisor-checklist">{reviewItems.map((item) => <label className="advisor-check-item" key={item}><input type="checkbox" checked={checkedItems.includes(item)} onChange={() => toggleReviewItem(item)} /><span>{item}</span></label>)}</div>
      </section>
      <div className="result-warning"><span aria-hidden="true">!</span><p>{result.usage_warning}</p></div>
      <div className="result-actions"><button className="button button-primary" type="button" onClick={onReset}><RotateCcw size={16} /> Start a new assessment</button>{onDashboard && <button className="button button-secondary" type="button" onClick={onDashboard}><ArrowLeft size={15} /> Return to dashboard</button>}</div>
    </section>
  );
}
