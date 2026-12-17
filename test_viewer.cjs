const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
(async()=>{
  const browser = await chromium.launch({channel:'chrome'});
  try {
    for(const width of [390,1000]){
      const page=await browser.newPage({viewport:{width,height:850}});
      const errors=[];
      page.on('pageerror',e=>errors.push(e.message));
      await page.route('**/*',route=>{
        const url=new URL(route.request().url());
        const site=path.resolve(__dirname,'site');
        const file=path.join(site,url.pathname==='/'?'index.html':url.pathname);
        if(url.host==='gallery.test' && file.startsWith(site+path.sep) && fs.existsSync(file))
          return route.fulfill({path:file});
        errors.push(url.href);
        return route.abort();
      });
      await page.goto('http://gallery.test/');
      await page.waitForSelector('[data-role="results"]:visible',{timeout:8000});
      const select=page.locator('[data-role="movie"]').first();
      assert.equal(await select.locator('option').count(),206);
      await select.selectOption({index:0});
      await page.locator('.decay-comparison button').nth(1).click();
      assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
      assert.equal(await page.locator('p.relevance-plot').count(),9);
      assert(await page.locator('.decay-model svg').count());
      console.log('Gallery passed at',width);
      assert.deepEqual(errors,[]);
      await page.close();
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
