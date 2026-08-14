// tests/qa_screenshots.mjs — visual QA: drive the real app in real Chrome,
// screenshot every view, and fail loudly on console errors.
// Run: node web/tests/qa_screenshots.mjs  (vite dev must be up on 5174)
import puppeteer from 'puppeteer-core';
import { mkdirSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const OUT = resolve(dirname(fileURLToPath(import.meta.url)), '../../work/qa');
mkdirSync(OUT, { recursive: true });
const BASE = process.env.QA_BASE || 'http://127.0.0.1:5174';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const SHOTS = [
  { name: 'method', hash: '#/method', settle: 2500 },
  { name: 'moments', hash: '#/moments', settle: 2500 },
  { name: 'moment-demo', hash: '#/moments/demo-h2-8512', settle: 6000 },
  { name: 'sandbox', hash: '#/sandbox', settle: 9000 },
];

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--no-first-run', '--disable-gpu-sandbox', '--window-size=1560,980'],
  defaultViewport: { width: 1560, height: 980 },
});
const page = await browser.newPage();
const errors = [];
page.on('console', (m) => {
  if (m.type() === 'error') errors.push(`[console] ${m.text().slice(0, 300)}`);
});
page.on('pageerror', (e) => errors.push(`[pageerror] ${String(e).slice(0, 300)}`));

let failed = 0;
for (const s of SHOTS) {
  const before = errors.length;
  await page.goto(`${BASE}/${s.hash}`, { waitUntil: 'networkidle2', timeout: 30000 });
  await wait(s.settle);
  await page.screenshot({ path: `${OUT}/${s.name}.png` });
  const fresh = errors.slice(before);
  if (fresh.length) {
    failed++;
    console.error(`QA ${s.name}: ${fresh.length} error(s)`);
    for (const e of fresh.slice(0, 6)) console.error('   ', e);
  } else {
    console.log(`QA ${s.name}: clean → work/qa/${s.name}.png`);
  }
}
await browser.close();
process.exit(failed ? 1 : 0);
