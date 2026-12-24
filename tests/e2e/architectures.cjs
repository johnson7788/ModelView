'use strict';

/**
 * Architecture smoke for V0.2 import robustness: a top-2 routed MoE model and
 * a two-input vision-language fusion model, both imported through the real UI.
 */

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ROOT = path.resolve(__dirname, '../..');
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
    // Explicit paths below still work.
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
      // Next candidate.
    }
  }
  throw new Error('Cannot load Playwright; set PLAYWRIGHT_PATH.');
}

async function waitForParsedCard(page, name) {
  await page.waitForFunction(
    (expected) => {
      const cards = [...document.querySelectorAll('.model-card')];
      return cards.some(
        (card) => card.innerText.includes(expected) && card.innerText.includes('已解析'),
      );
    },
    name,
    { timeout: 60000 },
  );
  return page.locator('.model-card').filter({ hasText: name });
}

async function uploadPyTorch(page, name, folder) {
  const directory = path.join(ROOT, 'examples', folder);
  await page.getByLabel('PyTorch 模型代码').setInputFiles(path.join(directory, 'model.py'));
  await page.getByLabel('PyTorch 配置文件').setInputFiles(path.join(directory, 'config.json'));
  await page.getByLabel('PyTorch 权重文件').setInputFiles(path.join(directory, 'weights.safetensors'));
  await page.getByLabel('模型名称').fill(name);
  await page.getByRole('button', { name: '上传并解析 PyTorch' }).click();
  const card = await waitForParsedCard(page, name);
  return card;
}

function cardIdFromHref(href) {
  assert(href && href.includes('/models/'), 'model card link has no model id');
  return href.split('/').pop();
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
  const moeName = 'TinyMoE Demo';
  const multimodalName = 'TinyMultimodal Demo';
  try {
    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.getByRole('tab', { name: /PyTorch \/ Safetensors/ }).click();
    const moeCard = await uploadPyTorch(page, moeName, 'moe_demo');
    ids.push(cardIdFromHref(await moeCard.getByRole('link', { name: /打开结构/ }).getAttribute('href')));
    console.log('✓ MoE example imported through PyTorch code/config/Safetensors UI');
    const multimodalCard = await uploadPyTorch(page, multimodalName, 'multimodal_demo');
    ids.push(cardIdFromHref(await multimodalCard.getByRole('link', { name: /打开结构/ }).getAttribute('href')));
    console.log('✓ multimodal example imported through PyTorch code/config/Safetensors UI');

    const [moeIr, multimodalIr] = await Promise.all(
      ids.map(async (id) => await (await fetch(`${API_URL}/api/models/${id}/ir`)).json()),
    );
    assert(moeIr.summary.node_count === 47 && moeIr.summary.module_count === 7, 'MoE summary mismatch');
    assert(moeIr.metadata.trace_status === 'fx' && moeIr.metadata.warnings.length === 0, 'MoE FX warnings found');
    assert(moeIr.nodes.some((node) => node.op_type === 'topk'), 'MoE top-k router missing');
    assert(moeIr.nodes.filter((node) => node.parent_id === 'py:mod:moe.experts').length === 4, 'MoE experts missing');
    assert(multimodalIr.summary.input_count === 2, 'multimodal model should expose two inputs');
    assert(JSON.stringify(multimodalIr.inputs.map((tensor) => tensor.shape)) === JSON.stringify([[2, 3, 8, 8], [2, 6]]), 'multimodal input shapes mismatch');
    assert(multimodalIr.metadata.warnings.length === 0, 'multimodal FX warnings found');
    assert(multimodalIr.nodes.some((node) => node.name === 'fusion' && node.category === 'attention'), 'cross-modal fusion missing');
    console.log('✓ MoE 47 operators / 7 modules and multimodal two-input fusion IR verified');

    await moeCard.getByRole('link', { name: /打开结构/ }).click();
    await page.waitForSelector('.nv-studio-page');
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    assert((await page.locator('.detail-identity__copy h3').innerText()).trim() === 'moe', 'MoE default selection mismatch');
    await page.locator('.outline-chevron[aria-label="展开 moe"]').click();
    await page.locator('.outline-chevron[aria-label="展开 moe.experts"]').click();
    await page.locator('.outline-row__name').filter({ hasText: /^moe\.experts\.0$/ }).waitFor();
    await page.waitForTimeout(900);
    await page.screenshot({ path: path.join(ROOT, 'docs/model-workspace-moe.png') });
    console.log('✓ MoE module tree exposes 4 experts and renders in the Three.js scene');

    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.getByRole('tab', { name: /PyTorch \/ Safetensors/ }).click();
    const multimodalCardAgain = page.locator('.model-card').filter({ hasText: multimodalName });
    await multimodalCardAgain.getByRole('link', { name: /打开结构/ }).click();
    await page.waitForSelector('.nv-studio-page');
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    assert((await page.locator('.detail-identity__copy h3').innerText()).trim() === 'fusion', 'multimodal default selection mismatch');
    await page.locator('.outline-chevron[aria-label="展开 vision_encoder"]').click();
    await page.waitForTimeout(900);
    await page.screenshot({ path: path.join(ROOT, 'docs/model-workspace-multimodal.png') });
    console.log('✓ multimodal vision encoder, two inputs and fusion render in the workbench');
    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/architectures-failure.png') })
      .catch(() => {});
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
  console.error('ARCHITECTURE E2E FAILED:', error);
  process.exitCode = 1;
});
