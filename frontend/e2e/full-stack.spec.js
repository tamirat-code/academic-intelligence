import { expect, test } from '@playwright/test';

const API_URL = 'http://127.0.0.1:18000';
let sessionToken;

test.beforeAll(async ({ playwright }) => {
  const authApi = await playwright.request.newContext();
  const response = await authApi.post(`${API_URL}/api/v1/auth/bootstrap`, {
    data: { bootstrap_token: 'playwright-bootstrap-token-for-local-e2e-2026', username: 'e2e_admin', password: 'e2e administrator secure phrase 2026' },
  });
  expect([201, 409]).toContain(response.status());
  const login = await authApi.post(`${API_URL}/api/v1/auth/login`, { data: { username: 'e2e_admin', password: 'e2e administrator secure phrase 2026' } });
  expect(login.ok()).toBeTruthy();
  sessionToken = (await login.json()).access_token;
  await authApi.dispose();
});

test.beforeEach(async ({ page }) => {
  await page.addInitScript((token) => window.localStorage.setItem('sai_session_token', token), sessionToken);
});

async function fillActiveStage(page) {
  const fields = page.locator('.form-stage [name]');
  const count = await fields.count();
  for (let index = 0; index < count; index += 1) {
    const control = fields.nth(index);
    if (await control.evaluate((element) => element.tagName === 'SELECT')) {
      await control.selectOption({ index: 1 });
    } else {
      await control.fill('1');
    }
  }
}

async function completeAndSubmit(page) {
  const fieldStageCount = (await page.locator('.step-button').count()) - 1;
  for (let index = 0; index < fieldStageCount; index += 1) {
    await fillActiveStage(page);
    await page.locator('.form-footer .button-primary').click();
    if (index < fieldStageCount - 1) {
      const nextSection = await page.locator('.step-button').nth(index + 1).innerText();
      await expect(page.locator('.step-button.step-active')).toContainText(nextSection);
    } else {
      await expect(page.getByRole('heading', { name: 'Review your information' })).toBeVisible();
    }
  }
  await page.getByRole('button', { name: /run research prediction/i }).click();
  await expect(page.getByText('Assessment report')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/research output only/i)).toBeVisible();
  await expect(page.getByText('Uncalibrated', { exact: true })).toBeVisible();
  const scenario = page.url().includes('first-semester') ? 'first-semester' : 'admission';
  await page.screenshot({ path: `test-results/result-${scenario}.png`, fullPage: true });
}

test('dashboard to admission prediction uses the real 24-field saved pipeline', async ({ page }) => {
  let submittedFeatureCount;
  page.on('request', async (request) => {
    if (request.url().includes('/api/v1/predict/admission?')) {
      submittedFeatureCount = Object.keys(request.postDataJSON()).length;
    }
  });
  await page.goto('/');
  await expect(page.locator('.desktop-sidebar .connection-value')).toHaveText('Connected');
  await page.getByRole('link', { name: /start a student assessment/i }).click();
  await expect(page.getByRole('heading', { name: 'Admission-stage assessment' })).toBeVisible();
  await completeAndSubmit(page);
  expect(submittedFeatureCount).toBe(24);
  await expect(page.getByText('Random Forest', { exact: true }).last()).toBeVisible();
  await page.evaluate(() => { window.print = () => { window.__printInvoked = true; }; });
  await page.getByRole('button', { name: 'Print or save as PDF' }).click();
  expect(await page.evaluate(() => window.__printInvoked)).toBe(true);
  await page.getByRole('button', { name: 'Return to dashboard' }).click();
  await expect(page.getByRole('heading', { name: 'Recent assessment results' })).toBeVisible();
  await page.getByRole('link', { name: 'Review result' }).click();
  await expect(page.getByRole('heading', { name: 'Prediction summary' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Human review checklist' })).toBeVisible();
});

test('dashboard to first-semester prediction uses the real 30-field saved pipeline', async ({ page }) => {
  let submittedFeatureCount;
  page.on('request', async (request) => {
    if (request.url().includes('/api/v1/predict/first-semester?')) {
      submittedFeatureCount = Object.keys(request.postDataJSON()).length;
    }
  });
  await page.goto('/');
  await expect(page.locator('.desktop-sidebar .connection-value')).toHaveText('Connected');
  await page.locator('a.pathway-card').nth(1).click();
  await expect(page.getByRole('heading', { name: 'First-semester review' })).toBeVisible();
  await completeAndSubmit(page);
  expect(submittedFeatureCount).toBe(30);
  await expect(page.getByText('Logistic Regression', { exact: true }).last()).toBeVisible();
});

test('incomplete and invalid values show errors, then corrected inputs can predict', async ({ page }) => {
  await page.goto('/predict/admission');
  await expect(page.locator('.desktop-sidebar .connection-value')).toHaveText('Connected');
  await page.getByRole('button', { name: /continue|review assessment/i }).click();
  await expect(page.getByText('This field is required.').first()).toBeVisible();

  const gradeInput = page.locator('[name="Previous qualification (grade)"]');
  await gradeInput.fill('-1');
  await page.getByLabel('Marital status').selectOption({ index: 1 });
  const stageFields = page.locator('.form-stage [name]');
  for (let index = 0; index < await stageFields.count(); index += 1) {
    const control = stageFields.nth(index);
    if (await control.evaluate((element) => element.tagName === 'SELECT')) {
      if (!(await control.inputValue())) await control.selectOption({ index: 1 });
    } else if (!(await control.inputValue())) await control.fill('1');
  }
  await page.getByRole('button', { name: /continue|review assessment/i }).click();
  await expect(page.getByText('Enter a value of 0 or greater.')).toBeVisible();
  await gradeInput.fill('125');
  await page.getByRole('button', { name: /continue|review assessment/i }).click();
  await fillActiveStage(page);
  await page.getByRole('button', { name: /continue/i }).click();
  await fillActiveStage(page);
  await page.getByRole('button', { name: /review assessment/i }).click();
  await page.getByRole('button', { name: /run research prediction/i }).click();
  await expect(page.getByText('Assessment report')).toBeVisible({ timeout: 30_000 });
});

test('API unavailable state can recover and retry against the real service', async ({ page }) => {
  await page.route('**/health', (route) => route.abort('failed'));
  await page.route('**/api/v1/models', (route) => route.abort('failed'));
  await page.goto('/predict/admission');
  await expect(page.getByRole('heading', { name: 'Prediction setup unavailable' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Retry API check' })).toBeVisible();

  await page.unroute('**/health');
  await page.unroute('**/api/v1/models');
  await page.getByRole('button', { name: 'Retry API check' }).click();
  await expect(page.locator('.desktop-sidebar .connection-value')).toHaveText('Connected');
  await expect(page.getByRole('heading', { name: 'Admission information' })).toBeVisible();
});

test('invalid direct API request returns a validation response without server details', async ({ request }) => {
  const response = await request.post(`${API_URL}/api/v1/predict/admission`, { headers: { Authorization: `Bearer ${sessionToken}` }, data: {} });
  expect(response.status()).toBe(422);
  const body = await response.json();
  expect(body.detail.length).toBeGreaterThan(0);
  expect(JSON.stringify(body)).not.toContain('Traceback');
});

test('layout stays usable and navigation wraps at desktop, tablet, and mobile widths', async ({ page }) => {
  for (const viewport of [{ width: 1440, height: 1000 }, { width: 820, height: 1024 }, { width: 390, height: 844 }]) {
    await page.setViewportSize(viewport);
    await page.goto('/');
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    const dimensions = await page.evaluate(() => ({
      viewportWidth: document.documentElement.clientWidth,
      pageWidth: document.documentElement.scrollWidth,
    }));
    expect(dimensions.pageWidth).toBeLessThanOrEqual(dimensions.viewportWidth + 1);
    await page.screenshot({ path: `test-results/visual-${viewport.width}.png`, fullPage: true });
  }
});

test('mobile navigation opens, navigates, and closes after selection', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await page.getByRole('button', { name: 'Open navigation' }).click();
  const mobileNav = page.getByLabel('Mobile navigation');
  await expect(mobileNav.getByRole('link', { name: 'First-semester prediction' })).toBeVisible();
  await mobileNav.getByRole('link', { name: 'First-semester prediction' }).click();
  await expect(page.getByRole('heading', { name: 'First-semester review' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Open navigation' })).toBeVisible();
});

test('advisor can register a reference, edit it, save a model assessment, and reopen history', async ({ page, request }) => {
  await page.goto('/students');
  await page.getByLabel('Non-identifying reference').fill('E2E-ADVISOR-01');
  await page.getByLabel('Academic profile (JSON)').fill('{"program":"Engineering","year":1}');
  await page.getByRole('button', { name: 'Add student' }).click();
  await expect(page.getByText('E2E-ADVISOR-01')).toBeVisible();
  await page.getByRole('button', { name: 'Open profile' }).click();
  await page.getByLabel('Academic profile JSON').fill('{"program":"Engineering","year":2}');
  await page.getByRole('button', { name: 'Save changes' }).click();
  await expect(page.getByText('Profile saved.')).toBeVisible();
  await page.getByRole('button', { name: 'Close' }).click();
  await page.goto('/assessment/new');
  await page.getByLabel('Student reference').selectOption({ label: 'E2E-ADVISOR-01' });
  await completeAndSubmit(page);
  await page.goto('/history');
  await expect(page.getByText('E2E-ADVISOR-01')).toBeVisible();
  const students = await request.get(`${API_URL}/api/v1/students`, { headers: { Authorization: `Bearer ${sessionToken}` }, params: { q: 'E2E-ADVISOR-01' } });
  expect(students.ok()).toBeTruthy();
  expect((await students.json())[0].profile.year).toBe(2);
});

test('administrator can create a cohort and view calculated department analytics', async ({ page }) => {
  await page.goto('/cohorts');
  await page.getByLabel('name').fill(`E2E Science ${Date.now()}`);
  await page.getByLabel('academic year').fill('2026/27');
  await page.getByLabel('department').fill('Science');
  await page.getByRole('button', { name: 'Create' }).click();
  await expect(page.getByText('E2E Science', { exact: false })).toBeVisible();
  await page.goto('/analytics');
  await expect(page.getByRole('heading', { name: 'Calculated from saved records' })).toBeVisible();
  await expect(page.getByText('Students', { exact: true })).toBeVisible();
  await expect(page.getByText('Cohort comparison')).toBeVisible();
});

test('batch workflow validates and predicts a matching admission CSV row', async ({ page, request }) => {
  const metadataResponse = await request.get(`${API_URL}/api/v1/models`);
  const model = (await metadataResponse.json()).models.find((item) => item.scenario === 'admission');
  const values = model.feature_names.map((name) => model.categorical_options[name]?.[0] ?? (name.includes('grade') || name === 'Admission grade' ? 120 : name === 'Age at enrollment' ? 20 : 1));
  const csv = `${model.feature_names.join(',')}\n${values.join(',')}\n`;
  await page.goto('/batch');
  await page.locator('input[type="file"]').setInputFiles({ name: 'admission.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
  await expect(page.getByText('1 rows loaded')).toBeVisible();
  await page.getByRole('button', { name: 'Run predictions' }).click();
  await expect(page.getByText(/Dropout|Enrolled|Graduate/).last()).toBeVisible({ timeout: 30_000 });
});
