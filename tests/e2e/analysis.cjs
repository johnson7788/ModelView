'use strict';

/**
 * V0.6 analysis acceptance: shared/trainable parameter accounting, per-layer
 * parameter table and framework cross-check, shape/dtype transitions, FLOPs
 * with explicit coverage, activation statistics, embedding previews, and
 * per-layer/per-head attention heatmaps on the multi-head attention example.
 */

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ROOT = path.resolve(__dirname, '../..');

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
    // Fallback candidates below.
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

async function uploadAndTrace(folder, name) {
  const directory = path.join(ROOT, 'examples', folder);
  const body = new FormData();
  body.append('name', name);
  body.append('version', 'v1');
  body.append(
    'code',
    new Blob([fs.readFileSync(path.join(directory, 'model.py'))], { type: 'text/x-python' }),
    'model.py',
  );
  body.append(
    'config',
    new Blob([fs.readFileSync(path.join(directory, 'config.json'))], {
      type: 'application/json',
    }),
    'config.json',
  );
  body.append(
    'weights',
    new Blob([fs.readFileSync(path.join(directory, 'weights.safetensors'))], {
      type: 'application/octet-stream',
    }),
    'weights.safetensors',
  );
  const upload = await fetch(`${API_URL}/api/models/pytorch`, { method: 'POST', body });
  assert(upload.status === 201, `${folder} upload failed: ${upload.status}`);
  const record = await upload.json();
  assert(
    (await fetch(`${API_URL}/api/models/${record.id}/parse`, { method: 'POST' })).status === 202,
    'parse did not start',
  );
  for (let attempt = 0; attempt < 100; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    const current = await (await fetch(`${API_URL}/api/models/${record.id}`)).json();
    if (current.parse_status === 'parsed') break;
    assert(current.parse_status !== 'failed', `parse failed: ${JSON.stringify(current.parse_error)}`);
    if (attempt === 99) throw new Error('parse timed out');
  }
  const trace = await fetch(`${API_URL}/api/models/${record.id}/trace`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: 'inference' }),
  });
  assert(trace.status === 201, `trace failed: ${trace.status}`);
  return record;
}

async function openAnalysis(page, modelId) {
  await page.goto(`${BASE_URL}/models/${modelId}`, { waitUntil: 'networkidle' });
  await page.waitForSelector('.nv-studio-page');
  await page.locator('.nv-view-tabs button').filter({ hasText: '计算分析' }).click();
  await page.waitForSelector('.analysis-panel');
  await page.waitForFunction(
    () => document.querySelector('.analysis-panel')?.getAttribute('data-analysis-ready') === 'true',
    null,
    { timeout: 15000 },
  );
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
  const ids = [];
  try {
    const textModel = await uploadAndTrace('pytorch_demo', 'TinyText Analysis');
    ids.push(textModel.id);
    await openAnalysis(page, textModel.id);

    const parameterBlock = page.locator('.analysis-block').filter({ hasText: '参数统计' });
    const parameterText = await parameterBlock.innerText();
    assert(parameterText.includes('3.3K') && parameterText.includes('3,312'), 'parameter total missing');
    assert(parameterText.includes('可训练参数') && parameterText.includes('一致'), 'framework check missing');
    assert(parameterText.includes('共享权重已按 tensor id 去重'), 'shared weight note missing');
    assert((await parameterBlock.locator('.analysis-layer-row').count()) >= 2, 'per-layer parameter rows missing');

    const flopsBlock = page.locator('.analysis-block').filter({ hasText: '计算量估算' });
    const flopsText = await flopsBlock.innerText();
    assert(flopsText.includes('87.8 KFLOPs'), 'estimated FLOPs missing');
    assert(flopsText.includes('matmul ×2') && flopsText.includes('softmax ×1'), 'uncovered op list missing');
    assert(flopsText.includes('bias 加法'), 'FLOPs method note missing');
    assert((await page.locator('.analysis-shape-list').getAttribute('data-analysis-shape-steps')) === '12', 'shape steps missing');
    assert((await page.locator('.analysis-shape-list').innerText()).includes('int64 [2, 8]'), 'input dtype/shape transition missing');
    assert((await page.locator('.analysis-attention-unavailable').innerText()).includes('encoder.attention'), 'unavailable attention annotation missing');
    assert((await page.locator('.analysis-activation-list').getAttribute('data-analysis-activations')) === '12', 'activation rows missing');
    assert((await page.locator('.analysis-vector-cells span').count()) === 16, 'embedding vector preview missing');
    assert((await page.locator('.analysis-embedding').innerText()).includes('Embedding'), 'embedding label missing');
    console.log('✓ params, FLOPs, shape transitions, activation stats, embedding and unavailable attention rendered');

    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('.analysis-head').getByRole('button', { name: /下载分析报告/ }).click(),
    ]);
    assert(download.suggestedFilename().includes(textModel.id), 'report filename missing model id');
    const report = JSON.parse(fs.readFileSync(await download.path(), 'utf8'));
    assert(report.measured.label === 'measured' && report.estimated.label === 'estimated', 'report does not separate measured/estimated');
    assert(report.measured.parameter_summary.total === 3312, 'report parameter summary missing');
    assert(report.measured.parameter_check.matches === true, 'report framework check missing');
    assert(report.estimated.flops.estimated_flops === 87808, 'report FLOPs missing');
    assert(report.attention.unavailable.includes('encoder.attention'), 'report unavailable attention list missing');
    console.log('✓ downloadable report separates measured fields from estimated FLOPs');

    const attentionModel = await uploadAndTrace('attention_demo', 'TinyAttention Analysis');
    ids.push(attentionModel.id);
    await openAnalysis(page, attentionModel.id);
    await page.locator('select[aria-label="Attention 层"]').waitFor();
    assert((await page.locator('select[aria-label="Attention 头"] option').count()) === 4, '4 attention heads missing');
    assert((await page.locator('.attention-heatmap-grid span').count()) === 64, 'attention heatmap is not 8×8');
    const firstLabel = await page.locator('.attention-heatmap-grid').getAttribute('aria-label');
    assert(firstLabel.includes('block.attention') && firstLabel.includes('头 1'), 'attention layer label missing');
    await page.locator('select[aria-label="Attention 头"]').selectOption('3');
    await page.waitForFunction(() =>
      document.querySelector('.attention-heatmap-grid')?.getAttribute('aria-label')?.includes('头 4'),
    );
    assert((await page.locator('.analysis-attention-unavailable').count()) === 0, 'expected no unavailable attention for MHA example');
    assert(
      (await page.locator('.analysis-block').filter({ hasText: '计算量估算' }).innerText()).includes('MultiheadAttention'),
      'attention container coverage note missing',
    );
    await page.locator('#analysis-attention-title').scrollIntoViewIfNeeded();
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(ROOT, 'docs/analysis-panel.png') });
    console.log('✓ per-layer / per-head attention heatmap and 4-head switching rendered');
    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/analysis-failure.png') })
      .catch(() => {});
    throw error;
  } finally {
    for (const id of ids) {
      await fetch(`${API_URL}/api/models/${id}`, { method: 'DELETE' }).catch(() => {});
    }
    await browser.close();
  }
}

main().catch((error) => {
  console.error('ANALYSIS E2E FAILED:', error);
  process.exitCode = 1;
});
