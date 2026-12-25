'use strict';

/**
 * 3D Explorer acceptance: view mode control bar, hierarchy depth, explode,
 * tensor-volume scaling, branch lanes and real Trace-driven execution steps.
 */

const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const MODEL_ID = 'example-tinytext-v1';

function must(condition, message) {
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
    // Use the explicit path candidates below.
  }
  candidates.push(
    path.join(process.env.HOME || '', '.npm-global/lib/node_modules/playwright'),
    '/Users/admin/.npm-global/lib/node_modules/playwright',
  );
  for (const candidate of candidates) {
    try {
      return require(candidate);
    } catch {
      // Try the next candidate.
    }
  }
  throw new Error('Cannot load Playwright; set PLAYWRIGHT_PATH.');
}

async function api(pathname, init) {
  const response = await fetch(`${API_URL}${pathname}`, init);
  must(response.ok, `API ${init?.method ?? 'GET'} ${pathname} failed: ${response.status}`);
  return response.status === 204 ? null : response.json();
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

  try {
    await fetch(`${API_URL}/api/models/${MODEL_ID}`, { method: 'DELETE' });
    await api('/api/examples/tinytext-v1/import', { method: 'POST' });
    await api(`/api/models/${MODEL_ID}/parse`, { method: 'POST' });
    for (let attempt = 0; attempt < 100; attempt += 1) {
      const record = await api(`/api/models/${MODEL_ID}`);
      if (record.parse_status === 'parsed') break;
      must(record.parse_status !== 'failed', 'TinyTextModel example parse failed');
      await new Promise((resolve) => setTimeout(resolve, 150));
    }
    const trace = await api(`/api/models/${MODEL_ID}/trace`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'inference' }),
    });
    must(trace.status === 'completed' && trace.events.length >= 10, 'real Trace was not created');

    await page.goto(`${BASE_URL}/models/${MODEL_ID}`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length > 0);
    const stage = page.locator('.scene3d--three');
    const nodeCount = async () => Number(await stage.getAttribute('data-layout-nodes'));

    must((await stage.getAttribute('data-scene-mode')) === 'architecture', 'default mode is not architecture');
    must((await page.locator('.scene3d-three__mode-tabs button').count()) === 5, 'five view modes missing');
    must(Number(await stage.getAttribute('data-depth-count')) >= 2, 'hierarchy depth must exceed one');
    const initialNodes = await nodeCount();
    must(initialNodes === 5, 'architecture should collapse the model into five stage volumes');
    must((await page.locator('.scene3d-three__label.is-stage').count()) === 5, 'stage volume labels missing');
    must(
      (await page.locator('.scene3d-three__label').allInnerTexts()).some((label) =>
        label.includes('encoder'),
      ),
      'architecture is missing the encoder stage volume',
    );
    console.log('✓ architecture mode renders stage volumes, depth info and the five-mode control bar');

    await page.getByRole('button', { name: '显示维度', exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll('[data-label-meta="dimensions"]').length > 0);
    const dimensionText = await page.locator('[data-label-meta="dimensions"]').first().innerText();
    must(dimensionText.includes('['), 'dimension labels do not contain a shape');
    await page.getByRole('button', { name: '显示参数', exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll('[data-label-meta="params"]').length > 0);
    must(
      (await page.locator('[data-label-meta="params"]').first().innerText()).includes('参数'),
      'parameter labels missing',
    );
    await page.getByRole('button', { name: '显示维度', exact: true }).click();
    await page.getByRole('button', { name: '显示参数', exact: true }).click();
    await page.getByRole('button', { name: '隐藏连接', exact: true }).click();
    must((await stage.getAttribute('data-show-edges')) === '0', 'hide-edges did not hide edges');
    await page.getByRole('button', { name: '显示连接', exact: true }).click();
    must((await stage.getAttribute('data-show-edges')) === '1', 'show-edges did not restore edges');

    await page.getByRole('button', { name: '展开全部', exact: true }).click();
    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForSelector('.react-flow__node');
    must((await page.locator('.react-flow__node').count()) > initialNodes, 'expand-all did not expand 2D nodes');
    await page.locator('.nv-view-tabs button').filter({ hasText: '3D 结构' }).click();
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    await page.getByRole('button', { name: '折叠全部', exact: true }).click();
    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.react-flow__node').length === 5);
    await page.locator('.nv-view-tabs button').filter({ hasText: '3D 结构' }).click();
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    await page.getByRole('button', { name: '整体布局', exact: true }).click();
    await page.waitForTimeout(300);
    must((await nodeCount()) === 5, 'overall layout should reset to the five stage volumes');
    must((await page.locator('.detail-empty').count()) === 1, 'overall layout should clear the selection');
    console.log('✓ show dimensions/params, hide edges, expand/collapse and overall layout controls work');

    await page.getByRole('button', { name: '选择阶段 encoder', exact: true }).click();
    await page.getByRole('tab', { name: '模块拆解', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-scene-mode') === 'explode');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-explode-child-count') === '7');
    must(
      (await page.locator('.scene3d-three__focus-label').innerText()).includes('encoder'),
      'explode focus label missing',
    );
    await page.getByRole('button', { name: '选择节点 encoder.attention', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-explode-child-count') === '9');
    must((await nodeCount()) === 9, 'exploded child count does not match the selected module');
    console.log('✓ module explode follows a selected child module to its own 9 direct children');

    await page.getByRole('tab', { name: 'Tensor 立体', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-scene-mode') === 'tensor');
    await page.waitForFunction(() => document.querySelector('.scene3d-tensor-card')?.getAttribute('data-has-trace-stats') === 'true');
    const tensorCard = await page.locator('.scene3d-tensor-card').innerText();
    must(tensorCard.includes('mean') && tensorCard.includes('std'), 'tensor stats card missing');
    must(Number(await stage.getAttribute('data-visible-tensor-count')) === 1, 'tensor focus should show one volume');
    await page.waitForFunction(
      () => document.querySelectorAll('.scene3d-three__axis-label').length >= 2,
    );
    must((await page.locator('.scene3d-three__axis-label').count()) >= 2, 'tensor axis labels missing');
    must((await page.locator('.scene3d-tensor-card__heatmap i').count()) > 0, 'real sample heatmap missing');
    console.log('✓ Tensor mode shows shape, dtype and real activation statistics from Trace');

    await page.getByRole('tab', { name: '分支网络', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-scene-mode') === 'branch');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label.is-branch-point').length > 0);
    must(Number(await stage.getAttribute('data-branch-points')) > 0, 'branch points missing');
    must(Number(await stage.getAttribute('data-branch-lanes')) > 1, 'branch lanes missing');
    console.log('✓ branch mode spreads lanes and marks fork nodes');

    await page.getByRole('tab', { name: '动态计算', exact: true }).click();
    await page.waitForFunction(
      (expected) =>
        document.querySelector('.scene3d--three')?.getAttribute('data-trace-total') === String(expected),
      trace.events.length,
    );
    const traceTotal = Number(await stage.getAttribute('data-trace-total'));
    must(traceTotal === trace.events.length, 'Trace event total mismatch');
    await page.waitForFunction(
      () => document.querySelectorAll('.scene3d-three__label.is-trace-active').length === 1,
    );
    await page.getByRole('button', { name: '下一步 Trace', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-trace-index') === '1');
    const eventText = await page.locator('.scene3d-tracebar__event').innerText();
    must(eventText.includes('seq 1') && eventText.includes('→'), 'Trace event details missing');
    await page.getByRole('button', { name: '播放 Trace', exact: true }).click();
    await page.waitForFunction(() => Number(document.querySelector('.scene3d--three')?.getAttribute('data-trace-index')) >= 3);
    await page.getByRole('button', { name: '暂停 Trace', exact: true }).click();
    const lastTraceIndex = trace.events.length - 1;
    await page.getByLabel('Trace 执行步骤').fill(String(lastTraceIndex));
    await page.waitForFunction(
      (expected) =>
        document.querySelector('.scene3d--three')?.getAttribute('data-trace-index') === String(expected),
      lastTraceIndex,
    );
    must(
      (await page.locator('.scene3d-tracebar__count').innerText()).replace(/\s+/g, ' ') ===
        `${trace.events.length} / ${trace.events.length}`,
      'Trace last-step counter mismatch',
    );
    await page.waitForFunction(
      () => document.querySelectorAll('.scene3d-three__label.is-trace-active').length === 1,
    );
    console.log(
      `✓ dynamic execution mode uses the real ${trace.events.length}-step Trace with play, pause, next and range stepping`,
    );

    must(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/scene3d-explorer-failure.png') })
      .catch(() => {});
    throw error;
  } finally {
    await fetch(`${API_URL}/api/models/${MODEL_ID}`, { method: 'DELETE' }).catch(() => {});
    await browser.close();
  }
}

main().catch((error) => {
  console.error('3D EXPLORER E2E FAILED:', error);
  process.exitCode = 1;
});
