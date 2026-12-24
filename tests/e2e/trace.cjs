'use strict';

/**
 * V0.4/V0.5 trace acceptance: isolated forward run, real hook events, timeline
 * playback with GSAP, event jump + inspector linkage, and replaying a saved
 * trace after reload without running the model again.
 */

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ROOT = path.resolve(__dirname, '../..');
const DEMO_DIR = path.join(ROOT, 'examples/pytorch_demo');
const KEEP_MODELS = process.env.KEEP_MODELS === '1';

function assert(condition, message) {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

function loadPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_PATH, 'playwright'];
  try {
    const root = execFileSync('npm', ['root', '-g'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (root) candidates.push(path.join(root, 'playwright'));
  } catch {
    // The fallback candidates below are enough.
  }
  candidates.push(
    path.join(process.env.HOME || '', '.npm-global/lib/node_modules/playwright'),
    '/Users/admin/.npm-global/lib/node_modules/playwright',
  );
  for (const candidate of candidates) {
    if (!candidate) continue;
    try {
      return require(candidate);
    } catch {
      // Try next candidate.
    }
  }
  throw new Error('Cannot load Playwright; set PLAYWRIGHT_PATH.');
}

async function uploadDemo() {
  const body = new FormData();
  body.append('name', `Trace E2E ${Date.now()}`);
  body.append('version', 'v1');
  body.append(
    'code',
    new Blob([fs.readFileSync(path.join(DEMO_DIR, 'model.py'))], { type: 'text/x-python' }),
    'model.py',
  );
  body.append(
    'config',
    new Blob([fs.readFileSync(path.join(DEMO_DIR, 'config.json'))], {
      type: 'application/json',
    }),
    'config.json',
  );
  body.append(
    'weights',
    new Blob([fs.readFileSync(path.join(DEMO_DIR, 'weights.safetensors'))], {
      type: 'application/octet-stream',
    }),
    'weights.safetensors',
  );
  const upload = await fetch(`${API_URL}/api/models/pytorch`, { method: 'POST', body });
  assert(upload.status === 201, `PyTorch upload failed: ${upload.status}`);
  const record = await upload.json();
  const parse = await fetch(`${API_URL}/api/models/${record.id}/parse`, { method: 'POST' });
  assert(parse.status === 202, 'parse did not start');
  for (let attempt = 0; attempt < 100; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    const current = await (await fetch(`${API_URL}/api/models/${record.id}`)).json();
    if (current.parse_status === 'parsed') return record;
    assert(current.parse_status !== 'failed', `parse failed: ${JSON.stringify(current.parse_error)}`);
  }
  throw new Error('PyTorch parse timed out');
}

async function traceIndex(page) {
  return Number(await page.locator('.trace-panel').getAttribute('data-trace-index'));
}

async function main() {
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1536, height: 1024 }, locale: 'zh-CN' });
  page.setDefaultTimeout(15000);
  const consoleErrors = [];
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
  });
  let tracePosts = 0;
  page.on('request', (request) => {
    if (request.method() === 'POST' && request.url().endsWith('/trace')) tracePosts += 1;
  });
  let modelId = null;
  try {
    const record = await uploadDemo();
    modelId = record.id;
    await page.goto(`${BASE_URL}/models/${modelId}`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.nv-studio-page');
    const traceTab = page.locator('.nv-view-tabs button').filter({ hasText: '动态演示' });
    assert(await traceTab.isEnabled(), 'dynamic trace tab is disabled for a PyTorch model');
    await traceTab.click();
    await page.waitForSelector('.trace-panel');
    await page.waitForFunction(() =>
      (document.querySelector('.trace-empty')?.textContent ?? '').includes('尚未采集真实前向 Trace'),
    );
    await page.getByRole('button', { name: /运行前向 Trace/ }).click();
    await page.waitForFunction(
      () => document.querySelector('.trace-panel')?.getAttribute('data-trace-event-count') === '15',
      null,
      { timeout: 60000 },
    );
    assert(tracePosts === 1, 'expected exactly one forward trace POST');
    const meta = await page.locator('.trace-meta').innerText();
    assert(meta.includes('inference') && meta.includes('example_inputs'), 'trace metadata missing mode/input source');
    assert((await page.locator('.trace-step-count').innerText()).trim() === '1 / 15', 'trace did not start at first call');
    assert((await page.locator('.trace-event').count()) === 15, 'trace event list missing calls');
    await page.waitForFunction(
      () => document.querySelector('.trace-call-detail__head strong')?.textContent === 'embedding',
    );
    const detailText = await page.locator('.trace-call-detail').innerText();
    assert(detailText.includes('STATIC MODEL IR') && detailText.includes('REAL RUN'), 'static/runtime comparison missing');
    assert(detailText.includes('[2, 8]') && detailText.includes('int64'), 'real input shape/dtype missing');
    assert((await page.locator('.detail-identity__copy h3').innerText()).trim() === 'embedding', 'trace index did not select its node');
    console.log('✓ isolated forward trace produced 15 hook events with real shapes and selection linkage');

    await page.getByRole('button', { name: /跳到第 5 次调用/ }).click();
    await page.waitForFunction(() => document.querySelector('.trace-panel')?.getAttribute('data-trace-index') === '4');
    assert((await page.locator('.trace-step-count').innerText()).trim() === '5 / 15', 'event jump did not update step counter');
    assert((await page.locator('.trace-call-detail__head strong').innerText()).trim() === 'encoder.attention.q_proj', 'event jump detail mismatch');
    assert((await page.locator('.detail-identity__copy h3').innerText()).trim() === 'encoder.attention.q_proj', 'event jump did not highlight selected node');
    await page.screenshot({ path: path.join(ROOT, 'docs/trace-playback.png') });
    console.log('✓ clicking an animated call highlights its IR node and shows that call\'s inputs/outputs');

    await page.getByRole('button', { name: '播放 Trace 回放' }).click();
    await page.waitForFunction(() => Number(document.querySelector('.trace-panel')?.getAttribute('data-trace-index')) > 4);
    await page.getByRole('button', { name: '暂停 Trace 回放' }).click();
    const pausedAt = await traceIndex(page);
    await page.waitForTimeout(500);
    assert((await traceIndex(page)) === pausedAt, 'pause did not stop GSAP timeline');
    await page.getByRole('button', { name: 'Trace 下一步' }).click();
    await page.waitForFunction((expected) => document.querySelector('.trace-panel')?.getAttribute('data-trace-index') === String(expected), pausedAt + 1);
    await page.getByRole('button', { name: 'Trace 上一步' }).click();
    await page.waitForFunction((expected) => document.querySelector('.trace-panel')?.getAttribute('data-trace-index') === String(expected), pausedAt);
    console.log('✓ GSAP timeline plays, pauses and steps through actual call order');

    const idBefore = await page.locator('.trace-panel').getAttribute('data-trace-id');
    const sequenceBefore = await page.locator('.trace-event__copy strong').allInnerTexts();
    assert(tracePosts === 1, 'unexpected extra forward inference before reload');
    await page.reload({ waitUntil: 'networkidle' });
    await page.waitForSelector('.nv-studio-page');
    await page.locator('.nv-view-tabs button').filter({ hasText: '动态演示' }).click();
    await page.waitForFunction(() => document.querySelector('.trace-panel')?.getAttribute('data-trace-event-count') === '15');
    assert(tracePosts === 1, 'replaying saved trace must not re-run the model');
    assert((await page.locator('.trace-panel').getAttribute('data-trace-id')) === idBefore, 'saved trace id changed after reload');
    const sequenceAfter = await page.locator('.trace-event__copy strong').allInnerTexts();
    assert(JSON.stringify(sequenceAfter) === JSON.stringify(sequenceBefore), 'saved trace order changed after reload');
    console.log('✓ saved trace replays the same call order after reload without another inference');
    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/trace-failure.png') })
      .catch(() => {});
    throw error;
  } finally {
    if (modelId && !KEEP_MODELS) {
      await fetch(`${API_URL}/api/models/${modelId}`, { method: 'DELETE' }).catch(() => {});
    }
    await browser.close();
  }
}

main().catch((error) => {
  console.error('TRACE E2E FAILED:', error);
  process.exitCode = 1;
});
