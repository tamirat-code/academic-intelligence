import { useMemo, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, LoaderCircle, LockKeyhole, Send } from 'lucide-react';
import { validateFormAgainstMetadata } from '../config/formFields';
import PredictionResult from './PredictionResult';

function makeStages(fields) {
  const stages = [];
  for (const item of fields) {
    let stage = stages.find((entry) => entry.name === item.section);
    if (!stage) {
      stage = { name: item.section, fields: [] };
      stages.push(stage);
    }
    stage.fields.push(item);
  }
  return stages;
}

function fieldValueIsComplete(value) {
  return value !== undefined && value !== null && String(value).trim() !== '';
}

export default function PredictionForm({ scenario, config, metadata, apiReady, onPredict }) {
  const schemaCheck = validateFormAgainstMetadata(config, metadata);
  const stages = useMemo(() => makeStages(config.fields), [config.fields]);
  const [values, setValues] = useState({});
  const [errors, setErrors] = useState({});
  const [activeStage, setActiveStage] = useState(0);
  const [pending, setPending] = useState(false);
  const [formError, setFormError] = useState('');
  const [result, setResult] = useState(null);

  const completedCount = config.fields.filter((item) => fieldValueIsComplete(values[item.apiName])).length;
  const progress = Math.round((completedCount / config.fields.length) * 100);
  const stage = stages[activeStage];

  function updateField(name, value) {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => ({ ...current, [name]: undefined }));
    setFormError('');
  }

  function validateFields(fields) {
    const nextErrors = {};
    for (const item of fields) {
      const raw = values[item.apiName];
      if (!fieldValueIsComplete(raw)) {
        nextErrors[item.apiName] = 'This field is required.';
        continue;
      }
      if (item.kind === 'decimal' || item.kind === 'integer') {
        const number = Number(raw);
        if (!Number.isFinite(number)) nextErrors[item.apiName] = 'Enter a finite number.';
        else if (item.kind === 'integer' && !Number.isInteger(number)) nextErrors[item.apiName] = 'Enter a whole number.';
        else if (item.min !== undefined && number < item.min) nextErrors[item.apiName] = `Enter a value of ${item.min} or greater.`;
      }
    }
    setErrors((current) => ({ ...current, ...nextErrors }));
    return Object.keys(nextErrors).length === 0;
  }

  function goForward() {
    if (validateFields(stage.fields)) setActiveStage((current) => Math.min(current + 1, stages.length - 1));
  }

  async function submit(event) {
    event.preventDefault();
    if (!validateFields(config.fields)) {
      const firstInvalid = stages.findIndex((item) => item.fields.some((field) => !fieldValueIsComplete(values[field.apiName])));
      if (firstInvalid >= 0) setActiveStage(firstInvalid);
      return;
    }
    if (!apiReady || !schemaCheck.valid) return;

    const payload = {};
    for (const item of config.fields) {
      const value = values[item.apiName];
      payload[item.apiName] = item.kind === 'category' || item.kind === 'integer' ? Number.parseInt(value, 10) : Number(value);
    }
    setPending(true);
    setFormError('');
    try {
      setResult(await onPredict(payload));
    } catch (error) {
      setFormError(error.message || 'Prediction could not be completed. Your entries are still here; please try again.');
    } finally {
      setPending(false);
    }
  }

  function resetForm() {
    setValues({});
    setErrors({});
    setActiveStage(0);
    setFormError('');
    setResult(null);
  }

  if (!schemaCheck.valid) {
    return <div className="state-panel state-error" role="alert"><LockKeyhole size={19} /><div><strong>Form unavailable</strong><p>{schemaCheck.reason} Model metadata must match before inputs can be submitted.</p></div></div>;
  }
  if (result) return <PredictionResult result={result} onReset={resetForm} scenarioLabel={config.title} />;

  return (
    <form className="prediction-form" onSubmit={submit} noValidate>
      <div className="form-progress-head">
        <div><span className="eyebrow">INPUT COMPLETION</span><strong>{completedCount} <span>of {config.fields.length} fields</span></strong></div>
        <span className="progress-percent">{progress}%</span>
      </div>
      <div className="progress-track" role="progressbar" aria-label="Form completion" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><span style={{ width: `${progress}%` }} /></div>

      <div className="stepper" aria-label="Form sections">
        {stages.map((item, index) => {
          const complete = item.fields.every((entry) => fieldValueIsComplete(values[entry.apiName]));
          return (
            <button
              key={item.name}
              type="button"
              className={`step-button ${activeStage === index ? 'step-active' : ''} ${complete ? 'step-complete' : ''}`}
              aria-current={activeStage === index ? 'step' : undefined}
              disabled={index > activeStage || pending}
              onClick={() => setActiveStage(index)}
            >
              <span className="step-number">{complete && index < activeStage ? <Check size={14} /> : `0${index + 1}`}</span>
              <span>{item.name}</span>
            </button>
          );
        })}
      </div>

      {!apiReady && <div className="state-panel state-warning" role="status"><LockKeyhole size={18} /><div><strong>Prediction service unavailable</strong><p>Entries will remain in this form. Connect the FastAPI service to submit.</p></div></div>}
      {formError && <div className="form-error-banner" role="alert"><strong>Could not complete prediction.</strong><span>{formError}</span></div>}

      <section className="form-stage" aria-labelledby="stage-title">
        <div className="form-stage-heading"><div><p className="eyebrow">SECTION {String(activeStage + 1).padStart(2, '0')} / {String(stages.length).padStart(2, '0')}</p><h2 id="stage-title">{stage.name}</h2></div><span className="stage-count">{stage.fields.length} inputs</span></div>
        <div className="field-grid">
          {stage.fields.map((item) => {
            const id = `${scenario}-${item.apiName.replace(/[^a-z0-9]+/gi, '-').toLowerCase()}`;
            const errorId = `${id}-error`;
            const helpId = `${id}-help`;
            const invalid = Boolean(errors[item.apiName]);
            return (
              <div className={`form-field ${item.kind === 'category' ? 'field-select' : ''}`} key={item.apiName}>
                <label htmlFor={id}>{item.label}<span aria-hidden="true" className="required-mark">*</span></label>
                {item.kind === 'category' ? (
                  <div className="select-wrap">
                    <select id={id} name={item.apiName} required value={values[item.apiName] ?? ''} aria-invalid={invalid} aria-describedby={`${helpId}${invalid ? ` ${errorId}` : ''}`} onChange={(event) => updateField(item.apiName, event.target.value)}>
                      <option value="" disabled>Select a trained code</option>
                      {(metadata.categorical_options[item.apiName] || []).map((code) => <option key={code} value={String(code)}>Code {code}</option>)}
                    </select>
                    <span className="select-caret" aria-hidden="true">⌄</span>
                  </div>
                ) : (
                  <input
                    id={id}
                    name={item.apiName}
                    type="number"
                    inputMode={item.kind === 'integer' ? 'numeric' : 'decimal'}
                    required
                    min={item.min}
                    step={item.step}
                    value={values[item.apiName] ?? ''}
                    aria-invalid={invalid}
                    aria-describedby={`${helpId}${invalid ? ` ${errorId}` : ''}`}
                    onChange={(event) => updateField(item.apiName, event.target.value)}
                  />
                )}
                <p className="field-help" id={helpId}>{item.help}</p>
                {invalid && <p className="field-error" id={errorId} role="alert">{errors[item.apiName]}</p>}
              </div>
            );
          })}
        </div>
      </section>

      <div className="form-footer">
        <button className="button button-secondary" type="button" disabled={activeStage === 0 || pending} onClick={() => setActiveStage((current) => Math.max(current - 1, 0))}>
          <ArrowLeft size={16} /> Previous section
        </button>
        {activeStage < stages.length - 1 ? (
          <button className="button button-primary" type="button" onClick={goForward}>Continue <ArrowRight size={16} /></button>
        ) : (
          <button className="button button-primary" type="submit" disabled={!apiReady || pending}>
            {pending ? <><LoaderCircle className="spin" size={16} /> Requesting prediction…</> : <>Submit for research prediction <Send size={16} /></>}
          </button>
        )}
      </div>
      <p className="form-footnote">Required fields are sent only to the configured research API. This interface does not save or profile student entries.</p>
    </form>
  );
}
