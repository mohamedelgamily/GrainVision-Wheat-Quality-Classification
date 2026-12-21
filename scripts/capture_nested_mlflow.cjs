const fs = require("node:fs");
const {chromium} = require(process.env.V2_PLAYWRIGHT || "playwright");
const root = "artifacts/nested";
const base = "http://127.0.0.1:5002";
const data = JSON.parse(fs.readFileSync(root + "/comparison.json"));
const experiment = base + "/#/experiments/" + data.experiment_id;

async function main() {
  const browser = await chromium.launch({executablePath:process.env.V2_CHROME, headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1560,height:1100}});
    page.setDefaultTimeout(20000);
    const save = filename => page.screenshot({path:root+"/mlflow/"+filename+".png",animations:"disabled"});
    fs.mkdirSync(root+"/mlflow",{recursive:true});
    await page.goto(experiment);
    await page.getByText("WheatSeedBelt — Nested Grouped Evaluation",{exact:true}).first().waitFor();
    await page.getByText("Dataset utilization and nested study audit",{exact:true}).first().waitFor();
    await save("01_nested_runs");
    await page.getByText("Dataset utilization and nested study audit",{exact:true}).first().click();
    await page.getByRole("tab",{name:/Artifacts/i}).click();
    await page.getByText("split_manifest.json",{exact:true}).click();
    await page.getByText(/developmen[t]|feature_hashes/).last().waitFor();
    await save("02_grouped_splits");
    const winner = data.models.find(row=>row.family==="logistic" && row.representation==="normalized");
    await page.goto(experiment+"/runs/"+winner.run_id);
    await page.getByText("outer_mean_macro_f1",{exact:true}).scrollIntoViewIfNeeded();
    await save("03_nested_metrics");
    await page.getByRole("tab",{name:/Artifacts/i}).click();
    await page.getByText("logistic_normalized_tuning.json",{exact:true}).click();
    await page.getByText(/outer_1/).first().waitFor();
    await save("04_inner_tuning");
    const ids = data.models.filter(x=>x.representation==="normalized" && x.family!=="majority").map(x=>x.run_id);
    await page.goto(base+"/#/compare-runs?runs="+encodeURIComponent(JSON.stringify(ids))+
                    "&experiments="+encodeURIComponent(JSON.stringify([String(data.experiment_id)])));
    await page.locator(".js-plotly-plot canvas.gl-canvas-context").first().waitFor();
    await save("05_nested_comparison");
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
