'use strict';

/**
 * Browser smoke test for the V0.1 acceptance path.
 *
 * Prerequisites: backend and frontend dev servers running, plus Playwright
 * available to Node (set PLAYWRIGHT_PATH if it is not resolvable by name).
 *
 *   MODELVIEW_BASE_URL=http://127.0.0.1:5173 \
 *   MODELVIEW_API_URL=http://127.0.0.1:8000 \
 *   PLAYWRIGHT_PATH="$HOME/.npm-global/lib/node_modules/playwright" \
 *   node tests/e2e/smoke.cjs
 *
 * Set KEEP_MODELS=1 to keep the uploaded demo model (useful for screenshots).
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');

const BASE_URL = (process.env.MODELVIEW_BASE_URL || 'http://127.0.0.1:5173').replace(/\/$/, '');
const API_URL = (process.env.MODELVIEW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const DEMO_PATH =
  process.env.MODELVIEW_DEMO_PATH ||
  path.resolve(__dirname, '../../examples/transformer/transformer_demo.onnx');
const KEEP_MODELS = process.env.KEEP_MODELS === '1';

function loadPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_PATH, 'playwright'];
  try {
    const root = execFileSync('npm', ['root', '-g'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (root) candidates.push(path.join(root, 'playwright'));
  } catch {
    // npm may not be on PATH in this environment; the other candidates still work.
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
  throw new Error(
    'Cannot load Playwright. Install it or set PLAYWRIGHT_PATH to an existing installation.',
  );
}

function assert(condition, message) {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

async function waitForNodeCount(page, count) {
  await page.waitForFunction(
    (expected) => document.querySelectorAll('.react-flow__node').length === expected,
    count,
    { timeout: 8000 },
  );
}

async function waitForEdgeCount(page, count) {
  await page.waitForFunction(
    (expected) => document.querySelectorAll('.react-flow__edge').length === expected,
    count,
    { timeout: 8000 },
  );
}

async function waitForNodeName(page, name) {
  await page.waitForFunction(
    (expected) =>
      [...document.querySelectorAll('.mv-node__name')].some(
        (element) => element.textContent?.trim() === expected,
      ),
    name,
    { timeout: 8000 },
  );
}

async function currentNames(page) {
  return (await page.locator('.mv-node__name').allInnerTexts()).map((name) => name.trim()).sort();
}

async function nodeRectsOverlap(page) {
  return page.evaluate(() => {
    const rects = [...document.querySelectorAll('.react-flow__node')].map((element) => ({
      name: element.querySelector('.mv-node__name')?.textContent || element.getAttribute('data-id'),
      rect: element.getBoundingClientRect().toJSON(),
    }));
    const collisions = [];
    for (let i = 0; i < rects.length; i += 1) {
      for (let j = i + 1; j < rects.length; j += 1) {
        const a = rects[i].rect;
        const b = rects[j].rect;
        if (a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top) {
          collisions.push(`${rects[i].name} × ${rects[j].name}`);
        }
      }
    }
    return collisions;
  });
}

async function selectSearchResult(page, query, preferredText) {
  const search = page.getByLabel('搜索模型节点');
  await search.fill(query);
  await page.waitForFunction(() => document.querySelectorAll('.outline-result').length > 0);
  const results = page.locator('.outline-result');
  let target = 0;
  if (preferredText) {
    for (let index = 0; index < (await results.count()); index += 1) {
      const text = (await results.nth(index).locator('.outline-result__top strong').innerText()).trim();
      if (text === preferredText) {
        target = index;
        break;
      }
    }
  }
  const chosen = (await results.nth(target).locator('.outline-result__top strong').innerText()).trim();
  await results.nth(target).click();
  return chosen;
}

async function main() {
  assert(fs.existsSync(DEMO_PATH), `demo ONNX missing: ${DEMO_PATH}`);
  const { chromium } = loadPlaywright();
  const browser = await chromium.launch({
    headless: true,
    // Headless shell needs SwiftShader for the Three.js WebGL1 context.
    args: ['--use-gl=angle', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: 'zh-CN' });
  page.setDefaultTimeout(12000);

  const consoleErrors = [];
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
  });

  let modelId = null;
  const name = `E2E Transformer ${Date.now()}`;
  try {
    await page.goto(`${BASE_URL}/library`, { waitUntil: 'networkidle' });
    await page.locator('h1').waitFor();
    assert((await page.locator('h1').innerText()).includes('模型探索'), 'library heading missing');

    // Upload through the real file input and wait for the parse state to settle.
    await page.locator('input[type=file]').setInputFiles(DEMO_PATH);
    await page.getByLabel('模型名称').fill(name);
    await page.getByRole('button', { name: /上传并开始解析/ }).click();
    await page.locator('.upload-feedback--success').waitFor({ timeout: 30000 });
    const card = page.locator('.model-card').filter({ hasText: name });
    await card.waitFor();
    assert((await card.innerText()).includes('已解析'), 'uploaded card is not parsed');
    const metrics = (await card.locator('.model-card__metrics').innerText()).replace(/\s+/g, ' ');
    assert(metrics.includes('36') && metrics.includes('6') && metrics.includes('40.5K'), `unexpected metrics: ${metrics}`);
    console.log('✓ upload → parse → model card (36 ops / 6 modules / 40.5K params)');

    const openLink = card.getByRole('link', { name: /打开结构/ });
    const href = await openLink.getAttribute('href');
    modelId = href.split('/').pop();
    await openLink.click();
    await page.waitForSelector('.nv-studio-page');
    await page.waitForTimeout(900);
    assert((await page.locator('.scene3d').count()) === 1, '3D structure stage missing');
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    assert(
      (await page.locator('.scene3d--three').getAttribute('data-layout-nodes')) === '5',
      'Three.js scene did not collapse into five architecture stage blocks',
    );
    assert(
      (await page.locator('.scene3d-three__label').allInnerTexts()).some((label) =>
        label.includes('Transformer block ×2'),
      ),
      'repeated Transformer block stage missing',
    );
    assert(
      (await page.locator('.scene3d__step-count').innerText()).trim() === '3 / 5',
      'default structural step is not block index',
    );
    assert((await page.locator('.detail-identity__copy h3').innerText()).includes('Attention'), 'default module detail missing');
    const attentionExplanation = page.locator('.detail-explanation');
    assert(
      (await attentionExplanation.getAttribute('data-explanation-match')) === 'true',
      'Attention explanation not matched',
    );
    const attentionExplanationText = await attentionExplanation.innerText();
    assert(
      attentionExplanationText.includes('Attention · 注意力机制') &&
        attentionExplanationText.includes('softmax(QK') &&
        attentionExplanationText.includes('看图提示'),
      'Attention explanation content missing',
    );
    assert(
      (await page.locator('[data-shape-context="true"]').innerText())
        .replace(/\s+/g, ' ')
        .includes('模型最终输出为 [batch, 8, 32]'),
      'node-vs-model output shape context missing',
    );
    assert(
      (await page.locator('.model-info-list').innerText()).includes('Block 层数'),
      'model info block-count label missing',
    );
    console.log('✓ neon workbench default: five stage volumes, structural playback and explanations');

    // Theme toggle should be real, persisted across reloads, and return cleanly to the dark default.
    assert(
      (await page.evaluate(() => document.documentElement.dataset.theme)) === 'dark',
      'default theme is not dark',
    );
    await page.getByRole('button', { name: '切换到浅色主题', exact: true }).click();
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'light');
    assert(
      (await page.evaluate(() => localStorage.getItem('modelview.theme'))) === 'light',
      'light theme preference was not persisted',
    );
    await page.waitForFunction(() => {
      const body = document.querySelector('.scene3d-three__body');
      return body ? getComputedStyle(body).backgroundImage.includes('251, 253, 255') : false;
    });
    assert((await page.locator('.scene3d-three__label').count()) === 5, 'light theme lost the stage labels');
    await page.reload({ waitUntil: 'networkidle' });
    await page.waitForSelector('.scene3d--three canvas.scene3d-three__canvas');
    await page.waitForFunction(() => document.querySelectorAll('.scene3d-three__label').length === 5);
    assert(
      (await page.evaluate(() => document.documentElement.dataset.theme)) === 'light',
      'light theme did not survive reload',
    );
    await page.getByRole('button', { name: '切换到深色主题', exact: true }).click();
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
    assert(
      (await page.evaluate(() => localStorage.getItem('modelview.theme'))) === 'dark',
      'dark theme preference was not persisted',
    );
    console.log('✓ light theme switch + reload persistence + return to dark');

    // The top-bar global search should also find module nodes while in a model workspace.
    await page.getByLabel('全局搜索').fill('Softmax');
    await page.getByLabel('全局搜索').press('Enter');
    await page.waitForFunction(() => document.querySelectorAll('.outline-result').length === 2);
    assert(page.url().includes('?q=Softmax'), 'global search did not update the workspace query');
    await page.getByLabel('全局搜索').fill('');
    await page.getByLabel('全局搜索').press('Enter');
    await page.waitForFunction(() => document.querySelectorAll('.outline-result').length === 0);
    console.log('✓ global search routes model results and workspace module searches');

    // Enter the functional 2D graph; the selected module is focused.
    await page.locator('.nv-view-tabs button').filter({ hasText: '2D 结构图' }).click();
    await page.waitForSelector('.react-flow__node');
    await waitForNodeCount(page, 17);
    assert((await page.locator('.mv-node.is-selected .mv-node__name').innerText()).trim() === 'Attention', '2D view did not preserve selected Attention');

    // Collapse all modules for the readable overview baseline.
    await page.locator('.graph-tool[aria-label="折叠全部模块"]').click();
    await waitForNodeCount(page, 6);
    await page.waitForTimeout(350);

    const initialNames = await currentNames(page);
    assert(initialNames.includes('Transformer block'), 'block module missing');
    assert(initialNames.includes('Prediction head'), 'head missing');
    assert(initialNames.includes('Token embedding'), 'embedding missing');
    const initialEdgeCount = await page.locator('.react-flow__edge').count();
    assert(initialEdgeCount > 0, 'initial edges missing');
    assert((await nodeRectsOverlap(page)).length === 0, 'initial layout has overlapping nodes');
    console.log('✓ initial 2D graph: 6 visible nodes, collapsed blocks, no overlaps');

    // The Maximize2 control is a real fullscreen toggle (not only fitView).
    const fullscreenViewport = page.viewportSize();
    const graphStage = page.locator('.graph-stage');
    await page.locator('.graph-tool[aria-label="全屏查看 2D 结构"]').click();
    await page.waitForFunction(
      () => document.querySelector('.graph-stage')?.dataset.fullscreen === 'true',
      null,
      { timeout: 8000 },
    );
    const fullscreenBox = await graphStage.boundingBox();
    assert(
      fullscreenBox &&
        Math.abs(fullscreenBox.width - fullscreenViewport.width) <= 1 &&
        Math.abs(fullscreenBox.height - fullscreenViewport.height) <= 1,
      '2D fullscreen did not fill the viewport',
    );
    assert(
      await page.evaluate(() => {
        const stage = document.querySelector('.graph-stage');
        return document.fullscreenElement === stage || stage.classList.contains('is-fullscreen');
      }),
      '2D fullscreen state is not active',
    );
    assert(
      (await page.locator('.graph-tool[aria-pressed="true"]').getAttribute('aria-label')) ===
        '退出全屏，返回 2D 结构',
      'fullscreen button did not switch to exit state',
    );
    await page.keyboard.press('Escape');
    await page.waitForFunction(
      () => document.querySelector('.graph-stage')?.dataset.fullscreen === 'false',
      null,
      { timeout: 4000 },
    );
    assert(
      !(await page.evaluate(() => Boolean(document.fullscreenElement))),
      'Escape did not leave 2D fullscreen',
    );
    await page.waitForTimeout(450);

    // Some embedded webviews reject requestFullscreen(): the CSS viewport
    // fallback must still toggle and exit with Escape.
    await page.evaluate(() => {
      Element.prototype.requestFullscreen = () => Promise.reject(new Error('blocked in test'));
    });
    await page.locator('.graph-tool[aria-label="全屏查看 2D 结构"]').click();
    await page.waitForFunction(
      () => document.querySelector('.graph-stage')?.dataset.fullscreen === 'true',
      null,
      { timeout: 4000 },
    );
    assert(
      await graphStage.evaluate((element) => element.classList.contains('is-fullscreen')),
      'CSS fullscreen fallback did not activate',
    );
    await page.keyboard.press('Escape');
    await page.waitForFunction(
      () => document.querySelector('.graph-stage')?.dataset.fullscreen === 'false',
      null,
      { timeout: 4000 },
    );
    console.log('✓ 2D fullscreen fills viewport, switches exit state, and exits via Esc; CSS fallback works');

    // Expand Block 1 using the outline chevron; its nested Attention stays collapsed.
    await page.locator('.outline-chevron[aria-label="展开 Transformer block"]').click();
    await waitForNodeCount(page, 17);
    const afterBlock = await currentNames(page);
    assert(afterBlock.includes('Attention'), 'block did not reveal Attention');
    assert(!afterBlock.includes('L1 · Softmax'), 'Attention should still be collapsed');
    assert((await nodeRectsOverlap(page)).length === 0, 'expanded block layout overlaps');
    console.log('✓ Block expand reveals 12 children; nested Attention stays collapsed');

    // Search a node that was hidden two levels deep.
    const chosen = await selectSearchResult(page, 'Softmax', null);
    assert(chosen.endsWith('Softmax'), `search did not return a Softmax node: ${chosen}`);
    await page.waitForFunction(
      (expected) =>
        document.querySelector('.mv-node.is-selected .mv-node__name')?.textContent?.trim() === expected,
      chosen,
    );
    await page.waitForTimeout(500);
    assert((await page.locator('.mv-node.is-selected').count()) === 1, 'expected one highlighted node');
    await page.waitForFunction(
      () =>
        document.querySelector('.detail-explanation')?.getAttribute('data-explanation-match') === 'true' &&
        document.querySelector('.detail-explanation')?.textContent?.includes('Softmax · 归一化指数'),
      null,
      { timeout: 4000 },
    );
    const softmaxExplanation = await page.locator('.detail-explanation').innerText();
    assert(softmaxExplanation.includes('概率分布'), 'Softmax explanation definition missing');
    assert(softmaxExplanation.includes('注意力权重'), 'Softmax explanation role missing');
    assert(softmaxExplanation.includes('相关算子：MatMul · Attention'), 'Softmax related ops missing');
    const inspector = await page.locator('.detail-panel').innerText();
    assert(
      !inspector.includes('注意力权重（示例）'),
      'ONNX inspector must not present a synthetic attention heatmap',
    );
    assert(inspector.includes('[batch, 8, 8]'), 'inspector shape missing');
    await page.locator('.detail-tabs button').filter({ hasText: '可视化' }).click();
    assert((await page.locator('.detail-panel').innerText()).includes('float32'), 'inspector dtype missing');
    await page.locator('.detail-tabs button').filter({ hasText: '参数' }).click();
    assert((await page.locator('.detail-panel').innerText()).includes('axis'), 'inspector operator attribute missing');
    await page.locator('.detail-tabs button').filter({ hasText: '概览' }).click();
    const selectedName = (await page.locator('.mv-node.is-selected .mv-node__name').innerText()).trim();
    const attentionNumber = selectedName.startsWith('L1') ? '1' : '2';
    console.log(`✓ search expands ancestors and focuses ${selectedName}`);

    // Directly click a sibling operator to verify the inspector follows canvas clicks.
    const scaleNode = page
      .locator('.mv-node')
      .filter({ has: page.locator('.mv-node__name', { hasText: new RegExp(`^L${attentionNumber} · Scale$`) }) });
    if ((await scaleNode.count()) === 1) {
      await scaleNode.click();
      await page.waitForFunction(
        (expected) => document.querySelector('.detail-identity__copy h3')?.textContent === expected,
        `L${attentionNumber} · Scale`,
      );
      assert((await page.locator('.detail-panel').innerText()).includes('参数量'), 'weighted Scale node lacks parameters');
      console.log('✓ canvas node click updates the inspector');
    }

    // Select Attention 2 through search, then double-click the canvas module.
    await page.getByLabel('搜索模型节点').fill('Attention 2');
    await page.waitForFunction(() => document.querySelectorAll('.outline-result').length > 0);
    const attentionResult = page
      .locator('.outline-result')
      .filter({ has: page.locator('.outline-result__top strong', { hasText: /^Attention 2$/ }) });
    assert((await attentionResult.count()) === 1, 'Attention 2 search result missing');
    await attentionResult.click();
    await page.waitForFunction(
      () => document.querySelector('.mv-node.is-selected .mv-node__name')?.textContent?.trim() === 'Attention 2',
    );
    const beforeDoubleClick = await page.locator('.react-flow__node').count();
    await page.locator('.mv-node.is-selected').dblclick();
    await waitForNodeCount(page, beforeDoubleClick + 3);
    await waitForNodeName(page, 'L2 · Softmax');
    await page.waitForTimeout(120);
    assert((await currentNames(page)).includes('L2 · Softmax'), 'double-click did not expand Attention 2');
    console.log('✓ double-click Attention 2 expands its four visible children');

    // Collapse everything and verify the overview returns to its original edge topology.
    await page.locator('.graph-tool[aria-label="折叠全部模块"]').click();
    await waitForNodeCount(page, 6);
    await waitForEdgeCount(page, initialEdgeCount);
    assert(JSON.stringify(await currentNames(page)) === JSON.stringify(initialNames), 'node set changed after collapse all');
    await page.getByLabel('搜索模型节点').fill('');
    await page.waitForSelector('.outline-chevron[aria-label="展开 Transformer block 2"]');
    await page.waitForTimeout(450);

    // Regression: expand a nested Attention, then collapse its parent Block.
    // Descendants must be hidden and cross-module edges must remap to the Block.
    await page.locator('.outline-chevron[aria-label="展开 Transformer block 2"]').click();
    await waitForNodeCount(page, 17);
    await page.locator('.outline-chevron[aria-label="展开 Attention 2"]').click();
    await waitForNodeCount(page, 20);
    await page.locator('.outline-chevron[aria-label="折叠 Transformer block 2"]').click();
    await waitForNodeCount(page, 6);
    await waitForEdgeCount(page, initialEdgeCount);
    assert(JSON.stringify(await currentNames(page)) === JSON.stringify(initialNames), 'hidden child leaked after parent collapse');
    console.log('✓ nested expand → parent collapse hides descendants and keeps edge count intact');

    // Return to the library and exercise the invalid-model error + retry path.
    await page.locator('.nv-brand').click();
    await page.waitForSelector('.nv-library-page');
    const brokenName = `E2E Broken ${Date.now()}`;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'modelview-e2e-'));
    const brokenPath = path.join(tmpDir, 'broken.onnx');
    fs.writeFileSync(brokenPath, 'this is definitely not an onnx file');
    await page.locator('input[type=file]').setInputFiles(brokenPath);
    await page.getByLabel('模型名称').fill(brokenName);
    await page.getByRole('button', { name: /上传并开始解析/ }).click();
    await page.locator('.upload-feedback--error').waitFor({ timeout: 30000 });
    const brokenCard = page.locator('.model-card').filter({ hasText: brokenName });
    await brokenCard.waitFor();
    const brokenText = await brokenCard.innerText();
    assert(brokenText.includes('解析失败'), 'failed status missing on broken model card');
    assert(brokenText.includes('无法解析'), 'error reason missing on broken model card');
    assert((await brokenCard.getByRole('button', { name: '重试解析' }).count()) === 1, 'retry button missing');
    console.log('✓ invalid ONNX shows a reason and a retry action');

    await brokenCard.getByRole('button', { name: new RegExp(`删除 ${brokenName}`) }).click();
    await brokenCard.getByRole('button', { name: '确认', exact: true }).click();
    await brokenCard.waitFor({ state: 'detached' });
    fs.rmSync(tmpDir, { recursive: true, force: true });
    console.log('✓ confirm-delete removes the failed model card');

    assert(consoleErrors.length === 0, `browser errors: ${consoleErrors.join(' | ')}`);
    console.log('\nE2E smoke passed.');
  } catch (error) {
    try {
      const artifact = path.resolve(__dirname, '../../.e2e-data');
      fs.mkdirSync(artifact, { recursive: true });
      await page.screenshot({ path: path.join(artifact, 'e2e-failure.png'), fullPage: true });
      console.error(`Failure screenshot: ${path.join(artifact, 'e2e-failure.png')}`);
    } catch {
      // best effort
    }
    throw error;
  } finally {
    if (modelId && !KEEP_MODELS) {
      try {
        const response = await fetch(`${API_URL}/api/models/${modelId}`, { method: 'DELETE' });
        if (response.status !== 204 && response.status !== 404) {
          console.error(`cleanup: unexpected DELETE status ${response.status}`);
        }
      } catch (error) {
        console.error(`cleanup failed: ${error.message}`);
      }
    }
    await browser.close();
  }
}

main().catch((error) => {
  console.error(`\nE2E FAILED: ${error.stack || error}`);
  process.exitCode = 1;
});
