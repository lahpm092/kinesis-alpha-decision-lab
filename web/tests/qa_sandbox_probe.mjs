// tests/qa_sandbox_probe.mjs — dynamic QA: let the sandbox actually play.
// Run: QA_BASE=http://127.0.0.1:5199 node web/tests/qa_sandbox_probe.mjs
import puppeteer from 'puppeteer-core';
import { mkdirSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const OUT = resolve(dirname(fileURLToPath(import.meta.url)), '../../work/qa');
mkdirSync(OUT, { recursive: true });
const BASE = process.env.QA_BASE || 'http://127.0.0.1:5174';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-first-run', '--window-size=1560,980'],
  defaultViewport: { width: 1560, height: 980 },
});
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e).slice(0, 240)));
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 240)); });

await page.goto(`${BASE}/#/sandbox`, { waitUntil: 'networkidle2' });
await wait(8000);                      // Rapier init + kickoff

const textOf = async (sel) =>
  page.$$eval(sel, (ns) => ns.map((n) => n.textContent.trim()).join(' | '))
    .catch(() => '(none)');

// speed the match up and let it run
const clickByText = async (txt) => page.evaluate((t) => {
  const b = [...document.querySelectorAll('button')]
    .find((x) => x.textContent.trim().toLowerCase() === t);
  if (b) { b.click(); return true; } return false;
}, txt);
console.log('kickoff clicked:', await clickByText('kick off'));
await wait(1200);
await clickByText('4×') || await clickByText('4x');
await wait(1500);
await page.screenshot({ path: `${OUT}/probe-t0.png` });
console.log('HUD@t0:', (await textOf('.hud, [class*=hud]')).slice(0, 300));
await wait(20000);
await page.screenshot({ path: `${OUT}/probe-t20.png` });
console.log('HUD@t20:', (await textOf('.hud, [class*=hud]')).slice(0, 300));
await wait(20000);
await page.screenshot({ path: `${OUT}/probe-t40.png` });
console.log('HUD@t40:', (await textOf('.hud, [class*=hud]')).slice(0, 300));
console.log('receipt-ish text:', (await textOf('[class*=receipt], [class*=notice]')).slice(0, 400));

// placement mode probe
await clickByText('setup');
await wait(800);
await page.mouse.click(700, 480);     // try to select something near midfield
await wait(800);
await page.screenshot({ path: `${OUT}/probe-setup.png` });
console.log('panel text:', (await textOf('.panel, [class*=panel]')).slice(0, 500));

console.log(errors.length ? `ERRORS (${errors.length}):` : 'no page errors');
for (const e of errors.slice(0, 8)) console.log('  ', e);
await browser.close();
process.exit(errors.length ? 1 : 0);
