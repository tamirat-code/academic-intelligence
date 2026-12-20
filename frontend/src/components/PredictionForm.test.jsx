import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import PredictionForm from './PredictionForm';
import { FORM_CONFIG } from '../config/formFields';

function makeMetadata(config) {
  return {
    feature_count: config.fields.length,
    feature_names: config.fields.map((item) => item.apiName),
    categorical_options: Object.fromEntries(
      config.fields.filter((item) => item.kind === 'category').map((item) => [item.apiName, [1, 2]]),
    ),
  };
}

function fillCurrentStage(container) {
  const activeStage = container.querySelector('.stepper .step-active');
  const stageName = activeStage.querySelector('span:last-child').textContent;
  const fields = FORM_CONFIG.admission.fields.filter((field) => field.section === stageName);
  for (const field of fields) {
    const control = Array.from(container.querySelectorAll('[name]')).find((item) => item.name === field.apiName);
    fireEvent.change(control, { target: { value: field.kind === 'category' ? '1' : '2' } });
  }
}

function fillAdmissionForm(container) {
  const stages = [...new Set(FORM_CONFIG.admission.fields.map((field) => field.section))];
  for (let index = 0; index < stages.length; index += 1) {
    fillCurrentStage(container);
    if (index < stages.length - 1) fireEvent.click(container.querySelector('.form-footer .button-primary'));
  }
  fireEvent.click(screen.getByRole('button', { name: /review assessment/i }));
}

const result = {
  predicted_class: 'Graduate',
  scenario: 'admission',
  model_name: 'Random Forest',
  model_version: 'phase3-selected',
  artifact_id: 'test-artifact-id',
  class_probabilities: { Dropout: 0.1, Enrolled: 0.2, Graduate: 0.7 },
  probability_note: 'Uncalibrated model outputs.',
  usage_warning: 'Research output only. Human review required.',
};

describe('PredictionForm', () => {
  it('requires current-stage values before continuing', () => {
    const { container } = render(<PredictionForm scenario="admission" config={FORM_CONFIG.admission} metadata={makeMetadata(FORM_CONFIG.admission)} apiReady onPredict={vi.fn()} />);
    fireEvent.click(container.querySelector('.form-footer .button-primary'));
    expect(screen.getAllByText('This field is required.').length).toBeGreaterThan(0);
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '0');
  });

  it('submits exact typed values and displays a successful result', async () => {
    let resolvePrediction;
    const onPredict = vi.fn(() => new Promise((resolve) => { resolvePrediction = resolve; }));
    const { container } = render(<PredictionForm scenario="admission" config={FORM_CONFIG.admission} metadata={makeMetadata(FORM_CONFIG.admission)} apiReady onPredict={onPredict} />);
    fillAdmissionForm(container);
    expect(screen.getByRole('heading', { name: 'Review your information' })).toBeInTheDocument();
    expect(container.querySelector('.review-privacy')).toHaveTextContent('This interface does not collect student names or IDs.');
    fireEvent.click(screen.getByRole('button', { name: /run research prediction/i }));
    expect(screen.getByRole('button', { name: /preparing assessment/i })).toBeDisabled();
    resolvePrediction(result);
    await screen.findByText('Assessment report');
    expect(onPredict).toHaveBeenCalledTimes(1);
    const sent = onPredict.mock.calls[0][0];
    expect(Object.keys(sent)).toHaveLength(24);
    expect(sent.Course).toBe(1);
    expect(typeof sent['Age at enrollment']).toBe('number');
    expect(screen.getByRole('heading', { name: 'Graduate' })).toBeInTheDocument();
    expect(screen.getByText('Uncalibrated')).toBeInTheDocument();
  });

  it('keeps entered values and displays a useful API failure message', async () => {
    const onPredict = vi.fn().mockRejectedValue(new Error('API validation failed.'));
    const { container } = render(<PredictionForm scenario="admission" config={FORM_CONFIG.admission} metadata={makeMetadata(FORM_CONFIG.admission)} apiReady onPredict={onPredict} />);
    fillAdmissionForm(container);
    const savedValue = '2';
    fireEvent.click(screen.getByRole('button', { name: /run research prediction/i }));
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('API validation failed.'));
    fireEvent.click(screen.getByRole('button', { name: /previous section/i }));
    fireEvent.click(screen.getByRole('button', { name: /previous section/i }));
    expect(container.querySelector('[name="Age at enrollment"]').value).toBe(savedValue);
  });

  it('disables submission while the research API is unavailable', () => {
    const { container } = render(<PredictionForm scenario="admission" config={FORM_CONFIG.admission} metadata={makeMetadata(FORM_CONFIG.admission)} apiReady={false} onPredict={vi.fn()} />);
    const stages = [...new Set(FORM_CONFIG.admission.fields.map((field) => field.section))];
    for (let index = 0; index < stages.length - 1; index += 1) {
      fillCurrentStage(container);
      fireEvent.click(container.querySelector('.form-footer .button-primary'));
    }
    fillCurrentStage(container);
    fireEvent.click(screen.getByRole('button', { name: /review assessment/i }));
    expect(screen.getByRole('button', { name: /run research prediction/i })).toBeDisabled();
    expect(screen.getByText(/Prediction service unavailable/)).toBeInTheDocument();
  });

  it('lets an advisor review and edit values before submission', () => {
    const { container } = render(<PredictionForm scenario="admission" config={FORM_CONFIG.admission} metadata={makeMetadata(FORM_CONFIG.admission)} apiReady onPredict={vi.fn()} />);
    fillAdmissionForm(container);
    expect(screen.getByRole('heading', { name: 'Review your information' })).toBeInTheDocument();
    expect(screen.getAllByText('Academic and financial context').length).toBeGreaterThan(0);
    fireEvent.click(screen.getAllByRole('button', { name: 'Edit section' })[0]);
    expect(screen.getByRole('heading', { name: 'Admission information' })).toBeInTheDocument();
    expect(container.querySelector('[name="Course"]')).toBeInTheDocument();
  });
});
