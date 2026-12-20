import { ArrowLeft, BadgeCheck, RotateCcw } from 'lucide-react';

const outcomeStyles = {
  Dropout: { icon: 'D', tone: 'outcome-dropout', description: 'The fitted model assigned this input to the Dropout class.' },
  Enrolled: { icon: 'E', tone: 'outcome-enrolled', description: 'The fitted model assigned this input to the Enrolled class.' },
  Graduate: { icon: 'G', tone: 'outcome-graduate', description: 'The fitted model assigned this input to the Graduate class.' },
};

export default function PredictionResult({ result, onReset, scenarioLabel }) {
  const outcome = outcomeStyles[result.predicted_class] || outcomeStyles.Enrolled;
  const probabilities = result.class_probabilities;
  return (
    <section className="result-panel" aria-labelledby="result-title" aria-live="polite">
      <div className="result-topline"><span className="result-check"><BadgeCheck size={18} /> Prediction returned</span><span className="artifact-pill">Artifact {result.artifact_id}</span></div>
      <div className="result-main">
        <div className={`outcome-mark ${outcome.tone}`} aria-hidden="true">{outcome.icon}</div>
        <div><p className="eyebrow">MODEL CLASSIFICATION</p><h2 id="result-title">{result.predicted_class}</h2><p>{outcome.description} It is not a confirmed future outcome.</p></div>
      </div>
      <div className="result-meta-grid">
        <div><span>Prediction scenario</span><strong>{scenarioLabel}</strong></div>
        <div><span>Saved model</span><strong>{result.model_name}</strong></div>
        <div><span>Model version</span><strong>{result.model_version}</strong></div>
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
      <div className="result-warning"><span aria-hidden="true">!</span><p>{result.usage_warning}</p></div>
      <div className="result-actions"><button className="button button-secondary" type="button" onClick={onReset}><RotateCcw size={16} /> Start another prediction</button><button className="text-button" type="button" onClick={onReset}><ArrowLeft size={15} /> Return to form</button></div>
    </section>
  );
}
