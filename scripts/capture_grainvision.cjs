const fs = require("node:fs");
const assert = require("node:assert/strict");
const { chromium } = require(process.env.V2_PLAYWRIGHT || "playwright");
const output = "artifacts/grainvision";
const local = ".v2/grainvision/private-captures";
const origin = process.env.GRAINVISION_URL || "http://127.0.0.1:8502";
const examples = JSON.parse(fs.readFileSync("artifacts/nested/demonstrations.json"));
const direct = JSON.parse(fs.readFileSync("artifacts/nested/demonstration_results.json"));
const labels = {Healthy:"Healthy appearance",Unhealthy:"Unhealthy appearance",FDK:"Fusarium-damaged appearance"};
fs.mkdirSync(output, {recursive:true});
fs.mkdirSync(local, {recursive:true});

async function screenshots(page, name, target, distributable = true) {
  const path = (distributable ? output : local) + "/" + name + ".png";
  const options = {path, animations:"disabled"};
  if (target) await target.screenshot(options);
  else await page.screenshot(options);
}

async function assertPrediction(page, expected) {
  await page.getByRole("heading",{name:labels[expected.prediction],exact:true}).waitFor();
  for (const [klass,p] of Object.entries(expected.probabilities)) {
    const value = await page.locator(`[data-label="${klass}"]`).innerText();
    assert.equal(value,(p*100).toFixed(1)+"%");
  }
}

async function main() {
  const browser = await chromium.launch({executablePath:process.env.V2_CHROME, headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},reducedMotion:"reduce"});
    page.setDefaultTimeout(30000);
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(origin);
    await page.getByText("Model ready",{exact:true}).waitFor();
    await page.locator(".sample img").first().waitFor();
    await page.locator(".sample img").evaluateAll(images => Promise.all(images.map(img => img.decode())));
    await screenshots(page,"01_main_with_samples",null,false);
    await page.getByRole("button",{name:"Hide sample images",exact:true}).click();
    await page.evaluate(() => window.scrollTo(0,0));
    await screenshots(page,"01_main");
    for (const test of direct) {
      await page.locator(".sample").filter({has:page.getByText(labels[test.reference],{exact:true})}).click();
      await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
      await assertPrediction(page,test);
      console.log(test.reference+" reference · "+test.prediction+" predicted · all three probabilities match direct Python");
    }
    const difficult = direct.findIndex(x=>x.reference!==x.prediction);
    const sampleFile = ".v2/expanded-study/images/"+examples[difficult].image;
    await page.getByRole("button",{name:"Inspect Another Kernel"}).click();
    await page.getByText("No image selected",{exact:true}).waitFor();
    assert.equal(await page.getByRole("heading",{name:"Classification result"}).count(),0);
    await page.locator("input[type=file]").setInputFiles(sampleFile);
    await page.locator(".preview-meta").getByText(examples[difficult].image,{exact:true}).waitFor();
    await page.getByRole("button",{name:"Show sample images",exact:true}).click();
    await page.locator(".preview img").evaluate(img => img.decode());
    await screenshots(page,"02_upload_preview_local",page.locator("#inspection"),false);
    await page.getByRole("button",{name:"Hide sample images",exact:true}).click();
    await screenshots(page,"02_upload_preview",page.locator("#inspection"));
    await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
    await assertPrediction(page,direct[difficult]);
    await page.locator(".sample").filter({has:page.getByText(labels[direct[difficult].reference],{exact:true})}).click();
    await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
    await assertPrediction(page,direct[difficult]);
    await page.getByText("Expert reference · "+labels[direct[difficult].reference],{exact:true}).waitFor();
    await screenshots(page,"03_prediction",page.locator(".results"));
    await page.getByRole("button",{name:"View image processing",exact:true}).click();
    const process = page.locator("#processing");
    await process.getByAltText("Segmentation mask",{exact:true}).waitFor();
    await screenshots(page,"04_processing",process);
    await page.getByRole("button",{name:"Show sample images",exact:true}).click();
    await process.getByAltText("Processed kernel",{exact:true}).evaluate(img => img.decode());
    await screenshots(page,"04_processing_local",process,false);
    await page.getByRole("button",{name:"Hide sample images",exact:true}).click();
    await page.getByRole("button",{name:"Why this prediction?",exact:true}).click();
    await page.locator(".finding").waitFor({timeout:120000});
    assert.equal(await page.locator(".positive").count()>0,true);
    assert.equal(await page.locator(".negative").count()>0,true);
    await screenshots(page,"05_explanation",page.locator("#explanation"));
    await page.getByRole("button",{name:"About",exact:true}).click();
    await page.getByRole("dialog",{name:"About GrainVision"}).waitFor();
    await screenshots(page,"06_about",page.getByRole("dialog",{name:"About GrainVision"}));
    await page.keyboard.press("Escape");
    await page.locator("input[type=file]").setInputFiles({name:"invalid.png",mimeType:"image/png",buffer:Buffer.from("bad input")});
    await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
    await page.getByRole("alert").getByText(/valid JPEG or PNG/).waitFor();
    assert.equal(await page.locator(".results").count(),0);
    console.log("Upload, reset, invalid-file rejection, real processing and live SHAP verified.");
    const transfer = await page.evaluateHandle(({bytes,name}) => {
      const file = new File([new Uint8Array(bytes)],name,{type:"image/png"});
      const dt = new DataTransfer();
      dt.items.add(file);
      return dt;
    }, {bytes:Array.from(fs.readFileSync(sampleFile)),name:"dragged-kernel.png"});
    await page.locator(".dropzone").dispatchEvent("drop",{dataTransfer:transfer});
    await page.getByText("dragged-kernel.png",{exact:true}).waitFor();
    await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
    await assertPrediction(page,direct[difficult]);
    console.log("Drag-and-drop capture matched direct Python probabilities.");
    for (const [name,width,height] of [["07_projector",1280,720],["08_mobile",390,844]]) {
      await page.setViewportSize({width,height});
      await page.reload();
      await page.getByText("Model ready",{exact:true}).waitFor();
      await page.getByRole("button",{name:"Hide sample images",exact:true}).click();
      await page.evaluate(() => window.scrollTo(0,0));
      const sizes = await page.evaluate(() => [document.documentElement.scrollWidth,window.innerWidth]);
      assert.equal(sizes[0],sizes[1],"Unexpected horizontal overflow");
      await screenshots(page,name);
      await page.locator(".sample").filter({has:page.getByText(labels[direct[difficult].reference],{exact:true})}).click();
      await page.getByRole("button",{name:"Analyze Kernel",exact:true}).click();
      await assertPrediction(page,direct[difficult]);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),true);
      console.log(`${name} layout and inspection verified at ${width} × ${height}`);
    }
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
}

main().catch(error => {console.error(error);process.exitCode=1;});
