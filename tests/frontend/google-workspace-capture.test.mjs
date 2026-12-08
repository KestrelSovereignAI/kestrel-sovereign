import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../../demos/google-workspace/capture.cjs', import.meta.url));

for (const { origin, demo, apiKey, error } of [
  { origin: 'https://console.example.test:8900', demo: '1', apiKey: 'fixture-key-value', error: /loopback origin/ },
  { origin: 'http://localhost:8888', demo: '1', apiKey: 'fixture-key-value', error: /port 8888/ },
  { origin: 'http://localhost:8900', demo: '', apiKey: 'fixture-key-value', error: /must be an isolated demo run/ },
  { origin: 'http://localhost:8900', demo: '1', apiKey: '', error: /set KESTREL_API_KEY/i },
]) {
  test(`Google capture refuses ${origin} before browser or file operations (${error.source})`, () => {
    const result = spawnSync(process.execPath, [script], {
      env: {
        ...process.env, KESTREL_URL: origin, KESTREL_DEMO_SERVER: demo, KESTREL_API_KEY: apiKey,
      },
      encoding: 'utf8',
      timeout: 2000,
    });
    assert.equal(result.status, 1);
    assert.match(result.stderr, error);
    assert.equal(result.stdout, '');
  });
}
