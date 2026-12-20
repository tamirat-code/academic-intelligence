const field = (apiName, label, kind, section, help, extra = {}) => ({
  apiName, label, kind, section, help, ...extra,
});

const admissionFields = [
  field('Marital status', 'Marital status', 'category', 'Admission information', 'Choose the integer category code supplied by your data source.'),
  field('Application mode', 'Application pathway', 'category', 'Admission information', 'The model expects a category code; the code labels are preserved as stored.'),
  field('Application order', 'Application order', 'category', 'Admission information', 'Choose a trained category code.'),
  field('Course', 'Academic course', 'category', 'Admission information', 'Choose a trained course code.'),
  field('Daytime/evening attendance', 'Attendance schedule', 'category', 'Admission information', 'Choose a trained category code.'),
  field('Previous qualification', 'Previous qualification', 'category', 'Admission information', 'Choose a trained qualification code.'),
  field('Previous qualification (grade)', 'Previous qualification grade', 'decimal', 'Admission information', 'Enter the numeric grade recorded at admission.', { min: 0, step: 'any' }),
  field('Admission grade', 'Admission grade', 'decimal', 'Admission information', 'Enter the numeric admission grade.', { min: 0, step: 'any' }),
  field('Age at enrollment', 'Age at enrollment', 'integer', 'Student background', 'Enter age as a whole number of years.', { min: 0, step: 1 }),

  field('Nacionality', 'Nationality code', 'category', 'Student background', 'The source feature is coded numerically; select a trained code.'),
  field("Mother's qualification", "Mother's education level", 'category', 'Student background', 'Choose a trained education category code.'),
  field("Father's qualification", "Father's education level", 'category', 'Student background', 'Choose a trained education category code.'),
  field("Mother's occupation", "Mother's occupation code", 'category', 'Student background', 'Choose a trained occupation code.'),
  field("Father's occupation", "Father's occupation code", 'category', 'Student background', 'Choose a trained occupation code.'),
  field('Displaced', 'Displaced status code', 'category', 'Student background', 'Choose a trained category code.'),
  field('Educational special needs', 'Educational support category', 'category', 'Student background', 'Choose a trained category code.'),
  field('Gender', 'Gender code', 'category', 'Student background', 'Choose a trained category code; no semantic code mapping is provided here.'),
  field('International', 'International status code', 'category', 'Student background', 'Choose a trained category code.'),

  field('Debtor', 'Debtor status code', 'category', 'Academic and financial context', 'Choose a trained category code.'),
  field('Tuition fees up to date', 'Tuition fee status code', 'category', 'Academic and financial context', 'Choose a trained category code.'),
  field('Scholarship holder', 'Scholarship status code', 'category', 'Academic and financial context', 'Choose a trained category code.'),
  field('Unemployment rate', 'Unemployment rate', 'decimal', 'Academic and financial context', 'Enter the numeric rate used by the source data.', { step: 'any' }),
  field('Inflation rate', 'Inflation rate', 'decimal', 'Academic and financial context', 'Enter the numeric rate used by the source data.', { step: 'any' }),
  field('GDP', 'GDP indicator', 'decimal', 'Academic and financial context', 'Enter the numeric indicator used by the source data.', { step: 'any' }),
];

const firstSemesterFields = [
  field('Curricular units 1st sem (credited)', 'Credited units', 'integer', 'First-semester academic progress', 'Whole-number count recorded for the first semester.', { min: 0, step: 1 }),
  field('Curricular units 1st sem (enrolled)', 'Enrolled units', 'integer', 'First-semester academic progress', 'Whole-number count recorded for the first semester.', { min: 0, step: 1 }),
  field('Curricular units 1st sem (evaluations)', 'Evaluations', 'integer', 'First-semester academic progress', 'Whole-number count recorded for the first semester.', { min: 0, step: 1 }),
  field('Curricular units 1st sem (approved)', 'Approved units', 'integer', 'First-semester academic progress', 'Whole-number count recorded for the first semester.', { min: 0, step: 1 }),
  field('Curricular units 1st sem (grade)', 'First-semester grade', 'decimal', 'First-semester academic progress', 'Enter the numeric grade recorded for the first semester.', { min: 0, step: 'any' }),
  field('Curricular units 1st sem (without evaluations)', 'Units without evaluations', 'integer', 'First-semester academic progress', 'Whole-number count recorded for the first semester.', { min: 0, step: 1 }),
];

export const FORM_CONFIG = {
  admission: {
    title: 'Admission-stage assessment',
    description: 'Use admission-time information to explore the earliest available research prediction scenario.',
    modelName: 'Random Forest',
    fields: admissionFields,
  },
  first_semester: {
    title: 'First-semester review',
    description: 'Add first-semester academic progress to the admission profile for the later prediction scenario.',
    modelName: 'Logistic Regression',
    fields: [...admissionFields, ...firstSemesterFields],
  },
};

export function validateFormAgainstMetadata(config, metadata) {
  if (!metadata) return { valid: false, reason: 'Model metadata is not available.' };
  const formNames = config.fields.map((item) => item.apiName);
  const modelNames = metadata.feature_names;
  if (formNames.length !== metadata.feature_count || new Set(formNames).size !== formNames.length) {
    return { valid: false, reason: 'The configured form has a feature count or duplicate-name mismatch.' };
  }
  if (formNames.length !== modelNames.length || formNames.some((name) => !modelNames.includes(name))) {
    return { valid: false, reason: 'The form fields do not match the selected model schema.' };
  }
  const categoryNames = config.fields.filter((item) => item.kind === 'category').map((item) => item.apiName).sort();
  const availableCategoryNames = Object.keys(metadata.categorical_options || {}).sort();
  if (categoryNames.length !== availableCategoryNames.length || categoryNames.some((name, i) => name !== availableCategoryNames[i])) {
    return { valid: false, reason: 'Categorical form fields do not match the model encoder metadata.' };
  }
  if (categoryNames.some((name) => metadata.categorical_options[name].length === 0)) {
    return { valid: false, reason: 'One or more categorical fields have no available trained codes.' };
  }
  return { valid: true, reason: '' };
}
