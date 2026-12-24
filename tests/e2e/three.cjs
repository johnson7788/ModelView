'use strict';

/**
 * V0.3 Three.js acceptance: WebGL scene over the shared Model IR, layer and
 * appearance controls, node selection, double-click expansion, return to
 * parent, orbit/zoom, and 2D ↔ 3D state preservation.
 */

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const DEMO_PATH =
  process.env.MODELVIEW_DEMO_PATH ||
  path.resolve(__dirname, '../../examples/transformer/transformer_demo.onnx');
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
    // Fall through to the explicit path candidates.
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
      // Try another candidate.
    }
  }
  throw new Error('Cannot load Playwright; set PLAYWRIGHT_PATH.');
}

async function uploadAndParse(name) {
  const body = new FormData();
  body.append('name', name);
  body.append('version', 'v1');
  body.append(
    'file',
    new Blob([fs.readFileSync(DEMO_PATH)], { type: 'application/octet-stream' }),
    'transformer_demo.onnx',
  );
  const upload = await fetch(`${API_URL}/api/models`, { method: 'POST', body });
  assert(upload.status === 201, `ONNX upload failed: ${upload.status}`);
  const record = await upload.json();
  const parse = await fetch(`${API_URL}/api/models/${record.id}/parse`, { method: 'POST' });
  assert(parse.status === 202, 'ONNX parse did not start');
  for (let attempt = 0; attempt < 100; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 250));
    const current = await (await fetch(`${API_URL}/api/models/${record.id}`)).json();
    if (current.parse_status === 'parsed') return record;
    assert(current.parse_status !== 'failed', `parse failed: ${JSON.stringify(current.parse_error)}`);
  }
  throw new Error('ONNX parse timed out');
}

async function main() {
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: 'zh-CN' });
  page.setDefaultTimeout(15000);
  const consoleErrors = [];
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
  });
  let modelId = null;
  try {
    const name = `E2E Three ${Date.now()}`;
    const record = await uploadAndParse(name);
    modelId = record.id;
    await page.goto(`${BASE_URL}/models/${modelId}`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 17);
    const stage = page.locator('.scene3d--three');
    assert((await stage.getAttribute('data-layout-nodes')) === '17', 'default 3D layout is not 17 nodes');
    assert(Number(await stage.getAttribute('data-layout-layers')) > 1, '3D layout has no depth layers');
    assert((await page.locator('.scene3d-three__label.is-selected').innerText()).trim() === 'Attention', 'selected Attention is not highlighted in 3D');
    console.log('✓ Three.js scene renders the shared 17-node IR and selected attention');

    await page.getByRole('button', { name: '打开 3D 图层显示' }).click();
    const blockLayer = page.getByLabel('显示图层 Transformer block', { exact: true });
    await blockLayer.uncheck();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '5');
    await blockLayer.check();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '17');
    await page.getByRole('button', { name: '打开 3D 图层显示' }).click();
    console.log('✓ 3D layer visibility hides a whole module band and restores it');

    await page.getByRole('button', { name: '打开 3D 外观设置' }).click();
    const spacing = page.getByLabel('层间距');
    await spacing.fill('8');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layer-spacing') === '8.00');
    const opacity = page.getByLabel('节点透明度');
    await opacity.fill('0.8');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-node-opacity') === '0.80');
    const edgesCheckbox = page.getByLabel('显示有向连接线');
    await edgesCheckbox.uncheck();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-show-edges') === '0');
    await edgesCheckbox.check();
    const colorInput = page.getByLabel('选中节点颜色');
    const originalColor = await colorInput.inputValue();
    await colorInput.fill('#ff5fd2');
    await page.waitForFunction(() =>
      document.querySelector('.scene3d-three__label.is-selected')?.getAttribute('style')?.includes('#ff5fd2'),
    );
    assert((await colorInput.inputValue()) !== originalColor, 'selected node color did not change');
    await page.getByRole('button', { name: '重置外观' }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layer-spacing') === '5.20');
    await page.getByRole('button', { name: '打开 3D 外观设置' }).click();
    console.log('✓ 3D appearance controls change layer spacing, opacity, edges and node color');

    const blockTwoLabel = page.getByRole('button', { name: '选择节点 Transformer block 2' });
    await blockTwoLabel.click();
    await page.waitForFunction(() => document.querySelector('.detail-identity__copy h3')?.textContent === 'Transformer block 2');
    await blockTwoLabel.dblclick();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '28');
    const returnButton = page.getByRole('button', { name: /返回上层，收起 Transformer block 2/ });
    await returnButton.waitFor();
    await returnButton.click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '17');
    console.log('✓ clicking a 3D node updates the inspector; double-click expands and 返回上层 collapses');

    await blockTwoLabel.dblclick();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '28');
    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.react-flow__node').length === 28);
    await page.locator('.nv-view-tabs button').filter({ hasText: '3D 结构' }).click();
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '28');
    assert((await page.locator('.detail-identity__copy h3').innerText()).trim() === 'Transformer block 2', 'selection was not preserved across 2D/3D');
    await page.getByRole('button', { name: /返回上层，收起 Transformer block 2/ }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '17');
    console.log('✓ 2D ↔ 3D preserves selection and the expanded module state');

    const canvas = page.locator('.scene3d-three__canvas');
    const box = await canvas.boundingBox();
    assert(box, '3D canvas has no bounding box');
    const attentionLabel = page.getByRole('button', { name: '选择节点 Attention' });
    const before = await attentionLabel.boundingBox();
    assert(before, 'selected 3D label missing');
    const startX = box.x + 60;
    const startY = box.y + box.height - 62;
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + 150, startY - 70, { steps: 12 });
    await page.mouse.up();
    await page.waitForTimeout(450);
    const afterOrbit = await attentionLabel.boundingBox();
    assert(afterOrbit && Math.hypot(afterOrbit.x - before.x, afterOrbit.y - before.y) > 8, 'orbit drag did not move the scene');
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.wheel(0, -420);
    await page.waitForTimeout(450);
    const afterZoom = await attentionLabel.boundingBox();
    assert(
      afterZoom && Math.hypot(afterZoom.x - afterOrbit.x, afterZoom.y - afterOrbit.y) > 5,
      'wheel did not zoom the camera',
    );
    const panStartX = box.x + 60;
    const panStartY = box.y + box.height - 62;
    await page.mouse.move(panStartX, panStartY);
    await page.mouse.down({ button: 'right' });
    await page.mouse.move(panStartX + 90, panStartY + 20, { steps: 8 });
    await page.mouse.up({ button: 'right' });
    await page.waitForTimeout(450);
    const afterPan = await attentionLabel.boundingBox();
    assert(
      afterPan && Math.hypot(afterPan.x - afterZoom.x, afterPan.y - afterZoom.y) > 5,
      'right-drag did not pan the camera',
    );
    await page.getByRole('button', { name: '重置视角' }).click();
    await page.waitForTimeout(350);
    const afterReset = await attentionLabel.boundingBox();
    assert(
      afterReset && Math.hypot(afterReset.x - before.x, afterReset.y - before.y) < 3,
      'reset view did not restore the initial fit',
    );
    console.log('✓ orbit drag, wheel zoom and right-drag pan work; reset view restores the fitted camera');
    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/three-failure.png') })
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
  console.error('THREE E2E FAILED:', error);
  process.exitCode = 1;
});
