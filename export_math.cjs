// Rebuild the three math-section PNGs from the site's own plots.
// Run with Playwright and Chrome installed. No network or site server is needed.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const site = path.resolve(__dirname,'viewer');
const dest = path.join(__dirname,'images/blog');
const markup = fs.readFileSync(path.join(site,'demo.html'),'utf8');
const img = name => '<p><a><img src="/'+name+'.png"></a></p>';

(async()=>{
  const browser = await chromium.launch({channel:'chrome',args:['--incognito','--disable-background-networking']});
  try {
    const page = await browser.newPage({viewport:{width:880,height:900},deviceScaleFactor:3});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',route=>route.abort());
    await page.setContent('<!doctype html><meta charset="utf-8"><div class="site-content"><div class="movie-math">'+
      img('decay_comparison_linear')+img('decay_components')+markup+'</div></div>');
    for (const file of ['country-relevance','movie-staying-power'])
      await page.addStyleTag({path:path.join(site,'assets/css/'+file+'.css')});
    await page.addStyleTag({content:'body,.movie-math,.movie-math .decay-figure {margin:0;border:0} .decay-figure .decay-switch,.decay-figure .relevance-title a.relevance-download{display:none !important}'});
    await page.addScriptTag({path:path.join(site,'assets/js/movie-decay-demo.js')});
    const chart = page.locator('.decay-comparison');
    for(const [i,name] of ['linear','log'].entries()){
      await chart.locator('button').nth(i).evaluate(b=>b.click());
      const points=await chart.locator('polyline').evaluateAll(lines=>lines.map(l=>Array.from(l.points,p=>p.y)));
      assert.equal(points.length,2);
      for(const [j,line] of points.entries()) {
        assert.equal(line.length,601);
        line.forEach((y,n)=>{
          const t=n/40, v=j?Math.exp(-Math.LN2*t):1/(1+t);
          assert(Math.abs(y-(i?16-278*Math.log10(v)/5:242-226*v))<.001);
        });
      }
      await chart.screenshot({path:path.join(dest,'decay_comparison_'+name+'.png')});
    }
    const [download]=await Promise.all([page.waitForEvent('download'),page.locator('.decay-model button.relevance-download').click()]);
    await download.saveAs(path.join(dest,'decay_components.png'));
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
