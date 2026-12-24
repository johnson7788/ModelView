'use strict';

/**
 * V0.2 browser acceptance: PyTorch code + config + Safetensors weights,
 * source location, module hierarchy, version switch, and a safe weights-only
 * prompt. Requires the same backend/frontend servers as smoke.cjs.
 */

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const DEMO_DIR = path.resolve(__dirname, '../../examples/pytorch_demo');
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
    // Other candidate paths may still work.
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
      // Try the next candidate.
    }
  }
  throw new Error('Cannot load Playwright; set PLAYWRIGHT_PATH.');
}

async function uploadSecondVersion(name, version) {
  const body = new FormData();
  body.append('name', name);
  body.append('version', version);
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
  const upload = await fetch(`${API_URL}/api/models/pytorch`, { method: 'POST', body });
  assert(upload.status === 201, `second version upload failed: ${upload.status}`);
  const record = await upload.json();
  const parse = await fetch(`${API_URL}/api/models/${record.id}/parse`, { method: 'POST' });
  assert(parse.status === 202, 'second version parse did not start');
  for (let attempt = 0; attempt < 80; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    const current = await (await fetch(`${API_URL}/api/models/${record.id}`)).json();
    if (current.parse_status === 'parsed') return record;
    assert(current.parse_status !== 'failed', `second version parse failed: ${JSON.stringify(current.parse_error)}`);
  }
  throw new Error('second version parse timed out');
}

async function main() {
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: 'zh-CN' });
  page.setDefaultTimeout(15000);
  const consoleErrors = [];
  page.on('pageerror', (error) => consoleErrors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text());
  });
  const ids = [];
  const name = `E2E PyTorch ${Date.now()}`;
  try {
    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.getByRole('tab', { name: /PyTorch \/ Safetensors/ }).click();
    await page.locator('#pytorch-upload-title').waitFor();
    assert((await page.locator('#pytorch-upload-title').innerText()).includes('PyTorch'), 'PyTorch panel missing');

    // A weight-only choice must prompt for architecture/code rather than pretend to parse.
    await page.getByLabel('PyTorch 权重文件').setInputFiles(path.join(DEMO_DIR, 'weights.safetensors'));
    await page.locator('.upload-message--warning').waitFor();
    assert((await page.locator('.upload-message--warning').innerText()).includes('请补充'), 'weight-only prompt missing');
    await page.getByLabel('PyTorch 模型代码').setInputFiles(path.join(DEMO_DIR, 'model.py'));
    await page.getByLabel('PyTorch 配置文件').setInputFiles(path.join(DEMO_DIR, 'config.json'));
    await page.getByLabel('模型名称').fill(name);
    await page.getByRole('button', { name: '上传并解析 PyTorch' }).click();
    await page.locator('.upload-feedback--success').waitFor({ timeout: 60000 });

    const card = page.locator('.model-card').filter({ hasText: name });
    await card.waitFor();
    ids.push((await card.getByRole('link', { name: /打开结构/ }).getAttribute('href')).split('/').pop());
    console.log('✓ PyTorch code + config + Safetensors upload parses to a model card');

    const second = await uploadSecondVersion(name, 'v2');
    ids.push(second.id);
    await page.reload({ waitUntil: 'networkidle' });
    await page.locator('h1').waitFor();
    await page.getByRole('tab', { name: /PyTorch \/ Safetensors/ }).click();
    const firstCard = page.locator('.model-card').filter({ hasText: name }).filter({ hasText: 'v1' });
    await firstCard.waitFor();
    await firstCard.getByRole('link', { name: /打开结构/ }).click();
    await page.waitForSelector('.nv-studio-page');
    await page.waitForTimeout(600);

    assert(
      (await page.locator('.detail-identity__copy h3').innerText()).trim() === 'encoder.attention',
      'PyTorch default selection should be the attention module',
    );
    const versionSelect = page.getByLabel('切换模型版本');
    await versionSelect.waitFor();
    assert((await versionSelect.locator('option').count()) === 2, 'version switcher missing second version');

    // Default selected module is a custom container; its source view shows the class.
    await page.locator('.detail-tabs button').filter({ hasText: '源码' }).click();
    await page.locator('.detail-source-code').waitFor();
    assert((await page.locator('.detail-source-meta').innerText()).includes('model.py'), 'source filename missing');
    assert(
      (await page.locator('.detail-source-line.is-highlight').innerText()).includes('class MiniAttention'),
      'container source line highlight missing',
    );

    // Expand a custom container in the outline and select a leaf module.
    await page.locator('.outline-chevron[aria-label="展开 encoder.attention"]').click();
    const qProjection = page.locator('.outline-row__name').filter({ hasText: /^encoder\.attention\.q_proj$/ });
    await qProjection.waitFor();
    await qProjection.click();
    await page.waitForFunction(
      () => document.querySelector('.detail-identity__copy h3')?.textContent?.trim() === 'encoder.attention.q_proj',
    );
    await page.waitForFunction(
      () => (document.querySelector('.detail-source-meta')?.textContent ?? '').includes('第 19 行'),
    );
    console.log('✓ source map points to model.py line 19 for encoder.attention.q_proj');

    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForSelector('.react-flow__node');
    await page.waitForFunction(
      () =>
        [...document.querySelectorAll('.mv-node.is-selected .mv-node__name')].some(
          (element) => element.textContent?.trim() === 'encoder.attention.q_proj',
        ),
    );
    console.log('✓ module tree → source map → 2D graph selection stays linked');

    await versionSelect.selectOption(second.id);
    await page.waitForURL(new RegExp(`/models/${second.id}$`));
    await page.waitForSelector('.nv-studio-page');
    await page.waitForFunction(
      () => document.querySelector('.detail-identity__copy h3')?.textContent?.trim() === 'encoder.attention',
    );
    assert((await page.getByLabel('切换模型版本').inputValue()) === second.id, 'version switch did not open v2');
    console.log('✓ model list versions open by record id without losing the workbench');
    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page.screenshot({ path: path.resolve(__dirname, '../../.e2e-data/pytorch-failure.png') }).catch(() => {});
    throw error;
  } finally {
    if (!KEEP_MODELS) {
      for (const id of ids) {
        await fetch(`${API_URL}/api/models/${id}`, { method: 'DELETE' }).catch(() => {});
      }
    }
    await browser.close();
  }
}

main().catch((error) => {
  console.error('PYTORCH E2E FAILED:', error);
  process.exitCode = 1;
});
