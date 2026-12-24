'use strict';

/**
 * V0.7 / V1.0 acceptance: compare a known-changed same-model version pair,
 * verify deterministic matching/metrics, shared 2D+3D diff highlighting,
 * export SVG/PNG/Model IR JSON with round-trip validation, and save/restore
 * the workspace view, expanded layout and selected node across a reload.
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { isDeepStrictEqual } = require('node:util');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ROOT = path.resolve(__dirname, '../..');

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

async function uploadAndTrace(folder, name, version) {
  const directory = path.join(ROOT, 'examples', folder);
  const body = new FormData();
  body.append('name', name);
  body.append('version', version);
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
  must(upload.status === 201, `${folder} upload failed: ${upload.status}`);
  const record = await upload.json();
  must(
    (await fetch(`${API_URL}/api/models/${record.id}/parse`, { method: 'POST' })).status === 202,
    'parse did not start',
  );
  for (let attempt = 0; attempt < 100; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    const current = await (await fetch(`${API_URL}/api/models/${record.id}`)).json();
    if (current.parse_status === 'parsed') break;
    must(current.parse_status !== 'failed', `parse failed: ${JSON.stringify(current.parse_error)}`);
    if (attempt === 99) throw new Error('parse timed out');
  }
  const trace = await fetch(`${API_URL}/api/models/${record.id}/trace`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: 'inference' }),
  });
  must(trace.status === 201, `trace failed: ${trace.status}`);
  const traceBody = await trace.json();
  return { record, trace: traceBody };
}

async function readDownloads(page, action) {
  const [download] = await Promise.all([page.waitForEvent('download'), action()]);
  return {
    suggested: download.suggestedFilename(),
    path: await download.path(),
  };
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
    const base = await uploadAndTrace('pytorch_demo', 'Compare TinyText', 'v1');
    ids.push(base.record.id);
    const changed = await uploadAndTrace('compare_demo_v2', 'Compare TinyText', 'v2');
    ids.push(changed.record.id);
    must(base.trace.flops_estimate.estimated_flops === 87808, 'base trace FLOPs mismatch');
    must(changed.trace.flops_estimate.estimated_flops === 128000, 'v2 trace FLOPs mismatch');

    await page.goto(`${BASE_URL}/compare?left=${base.record.id}&right=${changed.record.id}`, {
      waitUntil: 'networkidle',
    });
    await page.waitForSelector('.nv-compare-page');
    await page.waitForSelector('.compare-metrics');
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.compare-metric-row')].some(
        (row) => row.textContent.includes('计算量') && row.textContent.includes('128K'),
      ),
    );

    const pageText = await page.locator('.nv-compare-page').innerText();
    must(pageText.includes('Compare TinyText') && pageText.includes('v1') && pageText.includes('v2'), 'same-name versions not loaded together');
    must(pageText.includes('3.3K') && pageText.includes('3.9K') && pageText.includes('+552'), 'parameter comparison missing');
    must(pageText.includes('87.8K') && pageText.includes('128K') && pageText.includes('+40.2K'), 'FLOPs comparison missing');
    must(pageText.includes('token_ids · int64 [2, 8]') && pageText.includes('token_ids · int64 [2, 10]'), 'input shape comparison missing');
    must(pageText.includes('float32 [2, 8, 32]') && pageText.includes('float32 [2, 10, 40]'), 'output shape comparison missing');

    const countsText = (await page.locator('.compare-counts').textContent()).replace(/\s+/g, ' ');
    must(countsText.includes('新增 1') && countsText.includes('删除 1') && countsText.includes('修改 22'), 'node diff counts mismatch');
    must(countsText.includes('未确定 1 对'), 'uncertain pair count missing');
    must(countsText.includes('未确定连接 4'), 'uncertain connection propagation missing');
    must(countsText.includes('候选比较 1'), 'bounded candidate count missing');
    must((await page.locator('.compare-node-item').first().getAttribute('data-diff-status')) !== null, 'node status markers missing');
    must((await page.locator('.compare-node-item[data-diff-status="added"] strong').innerText()).includes('encoder.post_norm'), 'added node missing');
    must((await page.locator('.compare-node-item[data-diff-status="removed"] strong').innerText()).includes('encoder.attention.k_proj'), 'removed node missing');
    must((await page.locator('.compare-node-item[data-diff-status="modified"]').count()) === 22, 'modified count mismatch');
    must((await page.locator('.compare-uncertain-box').innerText()).includes('head'), 'uncertain head pair missing');
    must((await page.locator('.compare-uncertain-box').innerText()).includes('classifier'), 'uncertain classifier pair missing');
    must((await page.locator('.compare-node-list').getAttribute('data-node-diff-count')) === '25', 'node diff list incomplete');
    const embeddingItem = page.locator('.compare-node-item').filter({ hasText: /^embedding/ }).first();
    await embeddingItem.locator('summary').click();
    const embeddingChanges = await embeddingItem.innerText();
    must(embeddingChanges.includes('parameters.trainable'), 'trainable change missing from inspector');
    must(embeddingChanges.includes('parameters.details'), 'parameter detail change missing from inspector');

    await page.locator('.compare-diff-panel').getByRole('tab', { name: /连接差异/ }).click();
    must((await page.locator('.compare-edge-list').getAttribute('data-edge-diff-count')) === '18', 'edge diff list count mismatch');
    must((await page.locator('.compare-edge-item[data-diff-status="modified"]').count()) === 0, 'modified edge count mismatch');
    must((await page.locator('.compare-edge-item[data-diff-status="uncertain"]').count()) === 4, 'uncertain edge propagation missing');
    const uncertainEdge = page.locator('.compare-edge-item[data-diff-status="uncertain"]').first();
    await uncertainEdge.locator('summary').click();
    must((await uncertainEdge.innerText()).includes('未确定匹配'), 'uncertain edge reason missing');
    await page.locator('.compare-diff-panel').getByRole('tab', { name: /节点差异/ }).click();
    console.log('✓ two versions loaded together; deterministic node/edge diff summary is 1 add / 1 remove / 22 modify / 1 uncertain pair');

    await page.waitForFunction(() => document.querySelectorAll('.mv-node[data-diff-status]').length > 0);
    const collect2d = async () => page.locator('.mv-node[data-diff-status]').evaluateAll((nodes) =>
      Object.fromEntries(
        nodes
          .filter((node) => node.dataset.diffStatus !== 'unchanged')
          .map((node) => [node.dataset.nodeId, node.dataset.diffStatus]),
      ),
    );
    const collect3d = async () => page.locator('.scene3d-three__label[data-diff-status]').evaluateAll((labels) =>
      Object.fromEntries(labels.map((label) => [label.dataset.nodeId, label.dataset.diffStatus])),
    );
    let map2d = await collect2d();
    must(map2d['py:mod:encoder.post_norm'] === 'added', '2D added node not highlighted');
    must(map2d['py:mod:encoder.attention'] === 'modified', '2D modified node not highlighted');
    must(map2d['py:mod:classifier'] === 'uncertain', '2D uncertain node not highlighted');
    must(map2d['py:mod:head'] === 'uncertain', '2D uncertain left ghost not highlighted');
    must(!('py:mod:encoder.attention.k_proj' in map2d), 'nested removed node should need explicit expansion');
    await page.screenshot({ path: path.join(ROOT, 'docs/model-compare.png') });

    await page.locator('.compare-view-switch').getByRole('tab', { name: /3D 差异/ }).click();
    await page.waitForSelector('.scene3d[data-diff-enabled="true"] canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label[data-diff-status]').length > 0);
    let map3d = await collect3d();
    assert.deepStrictEqual(map3d, map2d, '3D diff labels differ from the 2D diff set');
    await page.screenshot({ path: path.join(ROOT, 'docs/model-compare-3d.png') });

    await page.locator('.compare-view-switch').getByRole('tab', { name: /2D 差异图/ }).click();
    await page.waitForSelector('.compare-stage .graph-tool[aria-label="展开全部模块"]');
    await page.locator('.compare-stage .graph-tool[aria-label="展开全部模块"]').click();
    await page.waitForFunction(() =>
      Boolean(document.querySelector('.mv-node[data-node-id="py:mod:encoder.attention.k_proj"]')),
    );
    map2d = await collect2d();
    must(map2d['py:mod:encoder.attention.k_proj'] === 'removed', '2D removed node not highlighted after expand-all');
    must(map2d['py:mod:encoder.feed_forward.activation'] === 'modified', '2D activation node not highlighted after expand-all');
    await page.locator('.compare-view-switch').getByRole('tab', { name: /3D 差异/ }).click();
    await page.waitForSelector('.scene3d[data-diff-enabled="true"] canvas.scene3d-three__canvas');
    await page.waitForFunction(() =>
      Boolean(document.querySelector('.scene3d-three__label[data-node-id="py:mod:encoder.attention.k_proj"]')),
    );
    map3d = await collect3d();
    assert.deepStrictEqual(map3d, map2d, '3D diff labels differ from the full 2D diff set');
    console.log('✓ 2D and 3D highlight the exact same node diff set (including left-only ghosts after expansion)');

    await page.goto(`${BASE_URL}/models/${base.record.id}`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.nv-studio-page');
    await page.waitForSelector('.nv-workspace-tools');
    await page.waitForFunction(() =>
      document.querySelector('.detail-identity__copy h3')?.textContent?.trim() === 'encoder.attention',
    );
    const svgDownload = await readDownloads(page, () =>
      page.getByRole('button', { name: '导出 SVG' }).click(),
    );
    must(svgDownload.suggested.endsWith('-structure.svg'), 'SVG filename missing');
    const svg = fs.readFileSync(svgDownload.path, 'utf8');
    must(svg.startsWith('<svg') && svg.includes('data-node-id="py:mod:encoder.attention"'), 'SVG export missing model nodes');
    must((svg.match(/data-node-id=/g) || []).length > 0, 'SVG has no node elements');
    must((await page.locator('.nv-workspace-tools__notice').innerText()).includes('SVG 已导出'), 'SVG notice missing');

    const pngDownload = await readDownloads(page, () =>
      page.getByRole('button', { name: '导出 PNG' }).click(),
    );
    must(pngDownload.suggested.endsWith('-structure.png'), 'PNG filename missing');
    const png = fs.readFileSync(pngDownload.path);
    must(png.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])), 'PNG signature invalid');
    must(png.readUInt32BE(16) > 900 && png.readUInt32BE(20) > 300, 'PNG dimensions too small');

    const jsonDownload = await readDownloads(page, () =>
      page.getByRole('button', { name: '导出结构 JSON' }).click(),
    );
    must(jsonDownload.suggested.endsWith('-structure.json'), 'JSON filename missing');
    const exported = JSON.parse(fs.readFileSync(jsonDownload.path, 'utf8'));
    const liveIr = await (await fetch(`${API_URL}/api/models/${base.record.id}/ir`)).json();
    assert.ok(isDeepStrictEqual(exported, liveIr), 'exported Model IR differs from live Model IR');
    await page.waitForFunction(() =>
      document.querySelector('.nv-workspace-tools__notice')?.textContent?.includes('结构 JSON 已导出并校验'),
    );
    console.log('✓ SVG and PNG downloads are real image files; structure JSON round-trips exactly to Model IR');

    await page.locator('.nv-view-tabs').getByRole('tab', { name: /2D 结构图/ }).click();
    await page.waitForSelector('.graph-tool[aria-label="折叠全部模块"]');
    await page.locator('.graph-tool[aria-label="折叠全部模块"]').click();
    await page.waitForSelector('.outline-chevron[aria-label="展开 encoder"]');
    await page.locator('.outline-chevron[aria-label="展开 encoder"]').click();
    await page.locator('.outline-row__main[title="encoder.norm2 · LayerNorm"]').click();
    await page.waitForFunction(() =>
      document.querySelector('.detail-identity__copy h3')?.textContent?.trim() === 'encoder.norm2',
    );
    await page.getByRole('button', { name: '保存工作区' }).click();
    await page.waitForFunction(() =>
      document.querySelector('.nv-workspace-tools__notice')?.textContent?.includes('工作区已保存'),
    );
    const saved = await page.evaluate((id) => {
      const raw = localStorage.getItem(`modelview.workspace.v1:${id}`);
      return raw ? JSON.parse(raw) : null;
    }, base.record.id);
    must(saved && saved.model.version === 'v1', 'snapshot missing model version');
    must(saved.view === '2d', 'snapshot view mismatch');
    must(saved.selected_node_id === 'py:mod:encoder.norm2', 'snapshot selection mismatch');
    assert.deepStrictEqual(Object.keys(saved.layout.expanded_modules), ['py:mod:encoder']);

    await page.reload({ waitUntil: 'networkidle' });
    await page.waitForSelector('.nv-workspace-tools');
    await page.waitForFunction(() =>
      document.querySelector('.nv-workspace-tools')?.getAttribute('data-workspace-saved') === 'true',
    );
    must((await page.locator('.nv-workspace-tools').getAttribute('data-workspace-view')) === '3d', 'reload should start from default view before restore');
    await page.getByRole('button', { name: '恢复工作区' }).click();
    await page.waitForFunction(() =>
      document.querySelector('.nv-workspace-tools')?.getAttribute('data-workspace-view') === '2d',
    );
    await page.waitForFunction(() =>
      document.querySelector('.detail-identity__copy h3')?.textContent?.trim() === 'encoder.norm2',
    );
    must(await page.locator('.outline-chevron[aria-label="折叠 encoder"]').isVisible(), 'restored encoder expansion missing');
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.mv-node.is-selected .mv-node__name')].some(
        (node) => node.textContent?.trim() === 'encoder.norm2',
      ),
    );
    const restoredSelectedNames = await page
      .locator('.mv-node.is-selected .mv-node__name')
      .evaluateAll((nodes) => nodes.map((node) => node.textContent?.trim()));
    must(restoredSelectedNames.includes('encoder.norm2'), 'restored selection is not highlighted in the 2D graph');
    const restoreNotice = await page.locator('.nv-workspace-tools__notice').innerText();
    must(restoreNotice.includes('v1') && restoreNotice.includes('2D 结构') && restoreNotice.includes('encoder.norm2'), 'restore notice missing verified state');
    console.log('✓ workspace snapshot restores model version v1, 2D view, encoder expansion and encoder.norm2 selection after reload');

    must(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/compare-failure.png') })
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
  console.error('COMPARE / EXPORT / RESTORE E2E FAILED:', error);
  process.exitCode = 1;
});
