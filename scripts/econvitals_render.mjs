// Renders https://econvitals.org in headless Chromium and saves the final DOM.
// The page builds its numbers with JavaScript, so a plain HTTP fetch only gets metadata.
//   node scripts/econvitals_render.mjs <out.html> <reason.txt>
// Never fails: on any problem it writes what it has (maybe nothing) and the reason, and exits 0.
import { chromium } from "playwright";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

const [htmlPath = "tmp/econvitals.html", reasonPath = "tmp/econvitals.reason"] = process.argv.slice(2);
const URL = "https://econvitals.org";
const MAIN = [
  "#sec-quick_lookup .mf-kpi",
  "#sec-surprise .mf-surprise-tile",
  "#sec-gdp .mf-tracker",
  "#sec-financial table.mf-table-grouped tbody tr",
  "#sec-fed .mf-stat",
];
const reasons = [];
let browser;
try {
  for (const p of [htmlPath, reasonPath]) mkdirSync(dirname(p), { recursive: true });
  browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 60000 });
  for (const sel of MAIN) {
    try {
      await page.waitForSelector(sel, { state: "attached", timeout: 45000 });
    } catch {
      reasons.push(`timed out waiting for ${sel}`);
    }
  }
  await page.waitForLoadState("networkidle", { timeout: 15000 }).catch(() => {});
  writeFileSync(htmlPath, await page.content());
} catch (e) {
  reasons.push(`render failed: ${String(e.message || e).split("\n")[0]}`);
} finally {
  if (browser) await browser.close().catch(() => {});
  try { writeFileSync(reasonPath, reasons.join("; ")); } catch {}
}
