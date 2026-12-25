'use strict';

/**
 * Built-in examples acceptance: seven cards appear on the library page, the
 * shelf one-click loads + parses and navigates to a real workspace, imported
 * state is reflected, and reloading an example is idempotent.
 */

const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5174').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ROOT = path.resolve(__dirname, '../..');
const EXAMPLE_IDS = ['example-transformer-demo', 'example-tinytext-v2', 'example-jepa-demo'];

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

async function apiJson(url) {
  const response = await fetch(url);
  must(response.ok, `API request failed: ${url} (${response.status})`);
  return response.json();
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
    const initialModels = await apiJson(`${API_URL}/api/models`);
    must(initialModels.total === 0, 'examples e2e expects an empty data directory');

    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.nv-example-shelf');
    await page.waitForFunction(() => document.querySelectorAll('.nv-example-card').length === 7);
    const sectionLayout = await page.locator('[data-library-section]').evaluateAll((sections) =>
      sections.map((section) => {
        const rect = section.getBoundingClientRect();
        return {
          id: section.getAttribute('data-library-section'),
          top: rect.top,
          width: rect.width,
          expanded: section.querySelector('button[aria-expanded]')?.getAttribute('aria-expanded'),
        };
      }),
    );
    must(
      JSON.stringify(sectionLayout.map((section) => section.id)) ===
        JSON.stringify(['import', 'example-shelf', 'collection']),
      'library sections should be ordered import → examples → models',
    );
    must(
      sectionLayout.every(
        (section) => Math.abs(section.width - sectionLayout[0].width) < 1,
      ),
      'library sections should share the same full width',
    );
    must(
      sectionLayout[0].top < sectionLayout[1].top && sectionLayout[1].top < sectionLayout[2].top,
      'import should sit above built-in examples and imported models',
    );
    must(sectionLayout[1].expanded === 'false', 'built-in examples should start collapsed');
    await page
      .locator('[data-library-section="example-shelf"] .nv-library-section__toggle')
      .click();
    must(
      (await page
        .locator('[data-library-section="example-shelf"] .nv-library-section__toggle')
        .getAttribute('aria-expanded')) === 'true',
      'built-in examples should expand from the toggle',
    );
    const slugs = await page.locator('.nv-example-card').evaluateAll((cards) =>
      cards.map((card) => card.getAttribute('data-example-slug')),
    );
    must(
      JSON.stringify(slugs) ===
        JSON.stringify([
          'transformer-demo',
          'tinytext-v1',
          'attention-demo',
          'moe-demo',
          'multimodal-demo',
          'tinytext-v2',
          'jepa-demo',
        ]),
      'built-in example order mismatch',
    );
    const shelfText = await page.locator('.nv-example-shelf').innerText();
    must(shelfText.includes('内置示例模型') && shelfText.includes('无需上传'), 'example shelf heading missing');
    const transformerCard = page.locator('.nv-example-card[data-example-slug="transformer-demo"]');
    const transformerText = await transformerCard.innerText();
    must(transformerText.includes('Transformer Demo') && transformerText.includes('ONNX'), 'Transformer Example card missing');
    must(transformerText.includes('36') && transformerText.includes('40.5K'), 'example summary metrics missing');
    must(transformerText.includes('Encoder ×2'), 'example highlights missing');
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(ROOT, 'docs/model-library-examples.png'), fullPage: true });

    await transformerCard.getByRole('button').click();
    await page.waitForURL('**/models/example-transformer-demo');
    await page.waitForSelector('.nv-studio-page', { timeout: 60000 });
    must((await page.locator('.nv-studio-page').innerText()).includes('Transformer Demo'), 'example workspace did not open');
    const transformerRecord = await apiJson(`${API_URL}/api/models/example-transformer-demo`);
    must(transformerRecord.parse_status === 'parsed', 'Transformer example was not parsed');
    must(transformerRecord.summary.node_count === 36, 'Transformer example summary mismatch');

    let catalog = await apiJson(`${API_URL}/api/examples`);
    let entry = catalog.items.find((item) => item.slug === 'transformer-demo');
    must(entry?.imported_model_id === 'example-transformer-demo', 'imported example id not reflected in catalog');
    must(entry?.imported_parse_status === 'parsed', 'imported parse status not reflected in catalog');

    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => document.querySelectorAll('.nv-example-card').length === 7);
    await page
      .locator('[data-library-section="example-shelf"] .nv-library-section__toggle')
      .click();
    const transformerAgain = page.locator('.nv-example-card[data-example-slug="transformer-demo"]');
    must(
      (await transformerAgain.getByRole('button').getAttribute('aria-label')).startsWith('打开示例'),
      'imported example should switch to an open action',
    );
    must(
      (await page.locator('.model-card').filter({ hasText: 'Transformer Demo' }).count()) === 1,
      'imported example missing from model archive',
    );
    await transformerAgain.getByRole('button').click();
    await page.waitForURL('**/models/example-transformer-demo');
    await page.waitForSelector('.nv-studio-page');
    must((await apiJson(`${API_URL}/api/models`)).total === 1, 'reopening an example created a duplicate record');

    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => document.querySelectorAll('.nv-example-card').length === 7);
    await page
      .locator('[data-library-section="example-shelf"] .nv-library-section__toggle')
      .click();
    const v2Card = page.locator('.nv-example-card[data-example-slug="tinytext-v2"]');
    must((await v2Card.innerText()).includes('TinyTextModel Demo'), 'v2 example missing');
    await v2Card.getByRole('button').click();
    await page.waitForURL('**/models/example-tinytext-v2');
    await page.waitForSelector('.nv-studio-page', { timeout: 60000 });
    const v2Record = await apiJson(`${API_URL}/api/models/example-tinytext-v2`);
    must(v2Record.parse_status === 'parsed' && v2Record.summary.total_parameters === 3864, 'v2 example parse mismatch');
    must((await apiJson(`${API_URL}/api/models`)).total === 2, 'second example launch state mismatch');
    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => document.querySelectorAll('.nv-example-card').length === 7);
    await page
      .locator('[data-library-section="example-shelf"] .nv-library-section__toggle')
      .click();
    const jepaCard = page.locator('.nv-example-card[data-example-slug="jepa-demo"]');
    const jepaText = await jepaCard.innerText();
    must(
      jepaText.includes('TinyJEPA World Model') &&
        jepaText.includes('EMA 目标编码器') &&
        jepaText.includes('3 输入 · 2 输出'),
      'JEPA example card missing',
    );
    await jepaCard.getByRole('button').click();
    await page.waitForURL('**/models/example-jepa-demo');
    await page.waitForSelector('.nv-studio-page', { timeout: 60000 });
    const jepaRecord = await apiJson(`${API_URL}/api/models/example-jepa-demo`);
    must(
      jepaRecord.parse_status === 'parsed' && jepaRecord.summary.total_parameters === 3776,
      'JEPA example parse mismatch',
    );
    must((await page.locator('.nv-studio-page').innerText()).includes('TinyJEPA World Model'), 'JEPA workspace did not open');
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 7);
    const jepaLabels = await page.locator('.scene3d-three__label').allInnerTexts();
    must(
      ['context_encoder', 'predictor', 'target_encoder', 'Output ×2'].every((part) =>
        jepaLabels.some((label) => label.includes(part)),
      ),
      'JEPA architecture labels missing',
    );
    const jepaInfo = await page.locator('.model-info-list').innerText();
    must(jepaInfo.includes('3 个') && jepaInfo.includes('2 个'), 'JEPA multi-input/output summary missing');
    console.log('✓ built-in shelf lists seven examples with metrics and highlight chips');
    console.log('✓ one click loads + parses Transformer Demo and opens its workspace');
    console.log('✓ imported state updates; reopening does not create duplicates; v2 example also opens');
    console.log('✓ JEPA world-model example exposes EMA target encoder, predictor and dual latent outputs');
    must(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
  } catch (error) {
    await page
      .screenshot({ path: path.resolve(__dirname, '../../.e2e-data/examples-failure.png') })
      .catch(() => {});
    throw error;
  } finally {
    for (const id of EXAMPLE_IDS) {
      await fetch(`${API_URL}/api/models/${id}`, { method: 'DELETE' }).catch(() => {});
    }
    await browser.close();
  }
}

main().catch((error) => {
  console.error('EXAMPLES E2E FAILED:', error);
  process.exitCode = 1;
});
