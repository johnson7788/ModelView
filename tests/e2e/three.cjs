'use strict';

/**
 * Three.js acceptance for the stage-volume architecture view:
 * five stage blocks, layer visibility, appearance/fullscreen controls,
 * stage selection, double-click to enter module explode, return to
 * architecture, 2D/3D selection continuity, and orbit/zoom/pan reset.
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
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    const stage = page.locator('.scene3d--three');
    assert((await stage.getAttribute('data-layout-nodes')) === '5', 'architecture did not collapse to 5 stage blocks');
    assert((await stage.getAttribute('data-scene-mode')) === 'architecture', 'default 3D mode is not architecture');
    assert((await stage.getAttribute('data-depth-count')) === '3', 'structure depth HUD is not 3');
    assert(
      (await page.locator('.scene3d-three__label.is-selected').innerText()).includes('Transformer block ×2'),
      'selected Attention did not highlight its parent stage volume',
    );
    console.log('✓ stage-volume architecture renders Input → Embedding → Transformer block ×2 → Head → Output');

    await page.getByRole('button', { name: '打开 3D 图层显示' }).click();
    const blockLayer = page.getByLabel('显示图层 Transformer block', { exact: true });
    await blockLayer.uncheck();
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.scene3d-three__label')].some((label) =>
        label.textContent?.includes('Transformer block 2'),
      ),
    );
    await blockLayer.check();
    await page.waitForFunction(() =>
      [...document.querySelectorAll('.scene3d-three__label')].some((label) =>
        label.textContent?.includes('Transformer block ×2'),
      ),
    );
    await page.getByRole('button', { name: '打开 3D 图层显示' }).click();
    console.log('✓ 3D layer visibility removes one repeated stage and restores the merged volume');

    const stageBlockButton = page.getByRole('button', {
      name: '选择阶段 Transformer block ×2',
      exact: true,
    });
    await stageBlockButton.click();
    assert(
      (await page.locator('.detail-identity__copy h3').innerText()).trim() === 'Transformer block',
      'stage selection did not map to its first module',
    );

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
    console.log('✓ 3D appearance controls change layer spacing, opacity, edges and stage face color');

    await stageBlockButton.dblclick();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-scene-mode') === 'explode');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '12');
    assert(
      (await page.locator('.detail-identity__copy h3').innerText()).trim() === 'Transformer block',
      'explode did not keep the selected block in the inspector',
    );
    await page.getByRole('button', { name: /返回分层架构/ }).click();
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-scene-mode') === 'architecture');
    await page.waitForFunction(() => document.querySelector('.scene3d--three')?.getAttribute('data-layout-nodes') === '5');
    console.log('✓ double-click a stage block enters module explode and returns to the architecture overview');

    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForSelector('.react-flow__node');
    const flowCount = await page.locator('.react-flow__node').count();
    assert(flowCount === 17, `2D view should keep the expanded block state (got ${flowCount} nodes)`);
    await page.locator('.nv-view-tabs button').filter({ hasText: '3D 结构' }).click();
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    assert(
      (await page.locator('.detail-identity__copy h3').innerText()).trim() === 'Transformer block',
      'selection was not preserved across 2D/3D',
    );
    console.log('✓ 2D ↔ 3D preserves selection; 2D expansion stays intact while 3D returns to the stage overview');

    const canvas = page.locator('.scene3d-three__canvas');
    const box = await canvas.boundingBox();
    assert(box, '3D canvas has no bounding box');
    // A peripheral landmark moves under rotation even when the center block is on the orbit axis.
    const blockLabel = page.getByRole('button', { name: '选择阶段 Input', exact: true });
    const before = await blockLabel.boundingBox();
    assert(before, 'selected stage label missing');
    const startX = box.x + 60;
    const startY = box.y + box.height - 62;
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + 150, startY - 70, { steps: 12 });
    await page.mouse.up();
    await page.waitForTimeout(450);
    const afterOrbit = await blockLabel.boundingBox();
    assert(afterOrbit && Math.hypot(afterOrbit.x - before.x, afterOrbit.y - before.y) > 8, 'orbit drag did not move the scene');
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.wheel(0, -420);
    await page.waitForTimeout(450);
    const afterZoom = await blockLabel.boundingBox();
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
    const afterPan = await blockLabel.boundingBox();
    assert(
      afterPan && Math.hypot(afterPan.x - afterZoom.x, afterPan.y - afterZoom.y) > 5,
      'right-drag did not pan the camera',
    );
    await page.getByRole('button', { name: '重置视角', exact: true }).click();
    await page.waitForTimeout(350);
    const afterReset = await blockLabel.boundingBox();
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
