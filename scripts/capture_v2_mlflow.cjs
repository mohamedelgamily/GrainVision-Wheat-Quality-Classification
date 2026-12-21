// Save unaltered screenshots from the running local MLflow application.
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.V2_PLAYWRIGHT || 'playwright');

const expanded = process.env.WSB_EXPANDED === '1';
const developmentOnly = expanded && process.env.WSB_CAPTURE_DEVELOPMENT === '1';
const artifact = path.resolve(expanded ? 'artifacts/expanded' : 'artifacts/v2');
const out = path.join(artifact, 'mlflow_screenshots');
const base = process.env.WSB_MLFLOW_URL || (expanded ? 'http://127.0.0.1:5002' : 'http://127.0.0.1:5000');
const summary = developmentOnly ? 'frozen_selection.json' : 'final_results.json';
const result = JSON.parse(fs.readFileSync(path.join(artifact, summary), 'utf8'));
const experimentId = result.mlflow_experiment_id || result.experiment_id;
const validation = JSON.parse(fs.readFileSync(path.join(artifact, 'validation_comparison.json'), 'utf8'));
const experiment = `${base}/#/experiments/${experimentId}`;
const modelName = expanded ? 'wheatseedbelt-appearance-expanded' : 'grain-quality-v2';
const registry = `${base}/#/models/${modelName}`;
const experimentName = expanded ? /WheatSeedBelt — Grain Quality/ : /Grain Quality V2/;
const finalTitle = role => `${role} ${expanded ? 'benchmark' : 'final'} evaluation`;
const issues = [];

function exactText(page, text) {
  return page.getByText(text, {exact: true}).first();
}

async function go(page, url, match) {
  await page.goto(url, {waitUntil: 'domcontentloaded'});
  await page.getByText(match).first().waitFor({state: 'visible', timeout: 12000});
}

async function save(page, filename, action) {
  const replace = new Set((process.env.V2_CAPTURE_REPLACE || '').split(','));
  if (fs.existsSync(path.join(out, filename)) && !replace.has(filename)) return;
  try {
    await action();
    await page.screenshot({path: path.join(out, filename), animations: 'disabled'});
    console.log(filename);
  } catch (error) {
    issues.push({filename, issue: error.message.split('\n')[0]});
  }
}

async function registryView(page, url) {
  await go(page, url, modelName);
  const dialog = page.getByRole('dialog').first();
  await dialog.waitFor({state: 'visible', timeout: 3200}).catch(() => {});
  if (await dialog.isVisible()) {
    const close = dialog.getByRole('button', {name: /close/i}).first();
    if (await close.count()) await close.click();
    else await dialog.locator('button').first().click();
    await dialog.waitFor({state: 'hidden', timeout: 8000});
  }
}

async function table(page) {
  await go(page, experiment, experimentName);
}

async function comparison(page, runs, text) {
  const ids = encodeURIComponent(JSON.stringify(runs));
  const experiments = encodeURIComponent(JSON.stringify([String(experimentId)]));
  await go(page, `${base}/#/compare-runs?runs=${ids}&experiments=${experiments}`, text);
  await page.locator('.js-plotly-plot canvas.gl-canvas-context').first().waitFor({timeout: 12000});
  if (expanded) {
    const combobox = page.getByRole('combobox').nth(1);
    const selector = combobox.locator('xpath=ancestor::*[contains(@class,"du-bois-light-select-selector")][1]');
    const selected = selector.locator('.du-bois-light-select-selection-item');
    if (!await selected.getByText('macro_f1', {exact: true}).count()) {
      await combobox.click();
      await page.locator('.du-bois-light-select-item-option-content').getByText('macro_f1', {exact: true}).click();
      await combobox.press('Escape');
    }
    const extras = selected.filter({hasNot: page.getByText('macro_f1', {exact: true})});
    while (await extras.count()) {
      await extras.first().locator('.du-bois-light-select-selection-item-remove').click();
    }
    await page.locator('.js-plotly-plot .axis-title').getByText('macro_f1', {exact: true}).waitFor();
  }
}

async function main() {
  fs.mkdirSync(out, {recursive: true});
  const context = await chromium.launchPersistentContext(path.resolve(expanded ? '.v2/expanded-study/browser-profile' : '.v2/browser-profile'), {
    executablePath: process.env.V2_CHROME || undefined,
    headless: true,
    viewport: {width: 1510, height: 1060},
    deviceScaleFactor: 1,
    timeout: 30000,
  });
  try {
    const page = context.pages()[0];
    if (!developmentOnly) await save(page, '01_experiment_runs.png', async () => {
      await table(page);
      await exactText(page, finalTitle('champion')).waitFor();
      await exactText(page, finalTitle('challenger')).waitFor();
    });
    await save(page, '02_experiment_comparison.png', () =>
      comparison(page,
        validation.filter(row => row.family !== 'majority').map(row => expanded ? row.run_id : row.validation_run_id),
        expanded ? /Model comparison: boosting/ : /boosting held-out validation/));
    await save(page, '03_hyperparameters.png', async () => {
      if (expanded) {
        await table(page);
        await page.getByText('Grouped hyperparameter search and learning curves', {exact: true}).first().click();
        await page.getByRole('tab', {name: /artifacts/i}).click();
        await exactText(page, 'hyperparameter_search.json').click();
      } else {
        const best = validation.find(row => row.family === 'forest');
        await go(page, `${experiment}/runs/${best.run_id}`, /forest group cross-validation/);
        await exactText(page, 'max_depth').scrollIntoViewIfNeeded({timeout: 8000});
      }
    });
    await save(page, '04_validation_metrics.png', async () => {
      const best = validation.find(row => row.family === result.champion.family);
      await go(page, `${experiment}/runs/${expanded ? best.run_id : best.validation_run_id}`,
        expanded ? new RegExp(`Model comparison: ${best.family}`) : new RegExp(`${best.family} held-out validation`));
      await exactText(page, expanded ? 'macro_f1' : 'validation_macro_f1').scrollIntoViewIfNeeded({timeout: 8000});
    });
    if (developmentOnly) return;
    await save(page, '05_final_evaluation.png', async () => {
      await comparison(page, [result.champion.run_id, result.challenger.run_id], finalTitle('champion'));
      await exactText(page, finalTitle('challenger')).waitFor({timeout: 8000});
    });
    for (const [prefix, role] of [['06', 'champion'], ['07', 'challenger']]) {
      await save(page, `${prefix}_${role}_run.png`, () =>
        go(page, `${experiment}/runs/${result[role].run_id}`, finalTitle(role)));
    }
    await save(page, '08_registered_models.png', () => registryView(page, `${base}/#/models`));
    await save(page, '09_versions_aliases.png', async () => {
      await registryView(page, registry);
      await page.waitForFunction(() => {
        const text = document.body.innerText;
        return /Aliases/.test(text) && /champion/.test(text) && /challenger/.test(text);
      }, undefined, {timeout: 10000});
    });
    await save(page, '10_model_artifacts.png', async () => {
      await go(page, `${experiment}/runs/${result.champion.run_id}`, finalTitle('champion'));
      await page.getByRole('tab', {name: /artifacts/i}).click();
      await exactText(page, 'model').waitFor();
    });
    await save(page, '11_explainability.png', async () => {
      if (expanded) await page.setViewportSize({width: 1960, height: 1130});
      await table(page);
      await page.getByRole('link', {name: /Champion permutation SHAP diagnostics/}).first().click();
      await page.getByRole('tab', {name: /artifacts/i}).click();
      const plot = exactText(page, 'shap_global.png');
      await plot.waitFor();
      if (expanded) {
        await plot.click();
        await page.waitForFunction(() => Array.from(document.images).some(img => img.complete && img.naturalWidth >= 400));
      }
    });
  } finally {
    await context.close();
    const check = developmentOnly ? 'development-capture-check.json' : 'capture-check.json';
    fs.writeFileSync(path.join(out, check), JSON.stringify(issues, null, 2) + '\n');
    console.log(JSON.stringify(issues, null, 2));
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
