// Run with node, Playwright and Chromium (or CHROME_BIN). Only the report file may load.
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
let chromium;
try {
    ({ chromium } = require("playwright"));
} catch (error) {
    if (error.code !== "MODULE_NOT_FOUND") throw error;
    console.error("Browser check needs Playwright for Node.");
    process.exit(77);
}

async function check(html, pdf) {
    let browser;
    try {
        browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || undefined });
    } catch (error) {
        if (!process.env.CHROME_BIN && /Executable doesn't exist/.test(error.message)) {
            console.error("Browser check needs Chromium or CHROME_BIN.");
            process.exitCode = 77;
            return;
        }
        throw error;
    }
    try {
        const context = await browser.newContext({ offline: true });
        const page = await context.newPage();
        const url = pathToFileURL(html).href;
        const attempts = [];
        page.on("request", req => {
            if (req.url() !== url && !req.url().startsWith("data:")) attempts.push(req.url());
        });
        await page.goto(url);
        const image = page.locator("figure img");
        assert(await image.evaluate(img => img.complete && img.naturalWidth > 600));
        const details = page.locator("details");
        const summary = details.locator("summary");
        assert.equal(await details.evaluate(el => el.open), false);
        await summary.focus();
        await page.keyboard.press("Enter");
        assert(await details.evaluate(el => el.open));
        assert(await page.getByRole("table", {name: "Monthly returns", exact: true}).isVisible());
        await summary.click();
        assert.equal(await details.evaluate(el => el.open), false);

        // A4 content box after the 15 mm margins. Print the default, collapsed screen state.
        await page.setViewportSize({ width: Math.floor(180 * 96 / 25.4), height: 1000 });
        await page.emulateMedia({media: "print"});
        const metrics = await page.evaluate(() => {
            const tables = [...document.querySelectorAll("table")];
            return {
                headers: tables.every(t => getComputedStyle(t.tHead).display === "table-header-group"),
                fits: tables.every(t => {
                    const box = t.getBoundingClientRect();
                    return box.width > 0 && box.right <= document.documentElement.clientWidth + 1;
                }),
                fontSize: Math.min(...tables.map(t => parseFloat(getComputedStyle(t).fontSize))),
            };
        });
        assert(metrics.headers && metrics.fits && metrics.fontSize >= 12, JSON.stringify(metrics));
        await page.pdf({path: pdf, preferCSSPageSize: true, printBackground: false});
        assert.deepEqual(attempts, []);
    } finally {
        await browser.close();
    }
}
check(...process.argv.slice(2)).catch(error => { console.error(error); process.exitCode = 1; });
