import { afterEach, describe, expect, it, vi } from 'vitest';
import { getHealth, getModels, predict } from './client';

afterEach(() => vi.unstubAllGlobals());

describe('API client', () => {
  it('loads health and model metadata from the configured API base', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ status: 'ok', models_loaded: true }) })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ models: [] }) });
    vi.stubGlobal('fetch', fetchMock);
    await expect(getHealth()).resolves.toEqual({ status: 'ok', models_loaded: true });
    await expect(getModels()).resolves.toEqual({ models: [] });
    expect(fetchMock.mock.calls.map(([url]) => String(url))).toEqual([
      expect.stringContaining('/health'), expect.stringContaining('/api/v1/models'),
    ]);
  });

  it('posts the exact payload to the scenario endpoint', async () => {
    const payload = { Course: 33, Target: undefined };
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ predicted_class: 'Graduate' }) });
    vi.stubGlobal('fetch', fetchMock);
    await expect(predict('admission', payload)).resolves.toEqual({ predicted_class: 'Graduate' });
    expect(String(fetchMock.mock.calls[0][0])).toContain('/api/v1/predict/admission');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ Course: 33 });
  });

  it('surfaces backend validation details and connection failures', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      json: async () => ({ detail: [{ loc: ['body', 'Course'], msg: 'Field required' }] }),
    }));
    await expect(predict('admission', {})).rejects.toThrow('Course: Field required');
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')));
    await expect(getHealth()).rejects.toThrow('research API is unavailable');
  });
});
