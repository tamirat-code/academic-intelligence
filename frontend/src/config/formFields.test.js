import { describe, expect, it } from 'vitest';
import { FORM_CONFIG, validateFormAgainstMetadata } from './formFields';

function metadataFor(config) {
  const categorical_options = Object.fromEntries(
    config.fields.filter((field) => field.kind === 'category').map((field) => [field.apiName, [0, 1]]),
  );
  return {
    feature_count: config.fields.length,
    feature_names: config.fields.map((field) => field.apiName),
    categorical_options,
  };
}

describe('prediction form contracts', () => {
  it('contains the two required feature counts and exact scenario distinction', () => {
    expect(FORM_CONFIG.admission.fields).toHaveLength(24);
    expect(FORM_CONFIG.first_semester.fields).toHaveLength(30);
    const admissionNames = new Set(FORM_CONFIG.admission.fields.map((field) => field.apiName));
    const extraNames = FORM_CONFIG.first_semester.fields.filter((field) => !admissionNames.has(field.apiName)).map((field) => field.apiName);
    expect(extraNames).toEqual([
      'Curricular units 1st sem (credited)',
      'Curricular units 1st sem (enrolled)',
      'Curricular units 1st sem (evaluations)',
      'Curricular units 1st sem (approved)',
      'Curricular units 1st sem (grade)',
      'Curricular units 1st sem (without evaluations)',
    ]);
    expect(FORM_CONFIG.admission.fields.some((field) => field.apiName.includes('2nd sem'))).toBe(false);
  });

  it('matches feature and categorical metadata from the model API', () => {
    for (const scenario of Object.keys(FORM_CONFIG)) {
      const config = FORM_CONFIG[scenario];
      expect(validateFormAgainstMetadata(config, metadataFor(config))).toEqual({ valid: true, reason: '' });
    }
  });

  it('blocks submission when the backend metadata differs', () => {
    const metadata = metadataFor(FORM_CONFIG.admission);
    metadata.feature_names[0] = 'not a backend feature';
    expect(validateFormAgainstMetadata(FORM_CONFIG.admission, metadata).valid).toBe(false);
  });
});
