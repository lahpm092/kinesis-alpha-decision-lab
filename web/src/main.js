// main.js — the shell's hash router.
//
//   ''            → moments (default)
//   #/moments     → match/moments.js
//   #/moments/<id>→ match/moments.js with ctx.id
//   #/sandbox     → lab/sandbox.js
//   #/method      → views/method.js
//   anything else → moments
//
// Views obey one contract: async render(mountEl, ctx) → dispose().
// ctx = { theme } (plus id on a deep moment link). The previous view's
// dispose() runs before the next render; a view that is still loading when
// the route changes is torn down the instant it resolves. Sibling modules
// (match/moments.js, lab/sandbox.js) are built in parallel by other hands —
// if an import fails the shell stays up and says so in plain mono.

import { T } from './core/theme.js';

const ROUTES = {
  moments: () => import('./match/moments.js'),
  sandbox: () => import('./lab/sandbox.js'),
  method: () => import('./views/method.js'),
};

function parseHash() {
  const h = (location.hash || '').replace(/^#\/?/, '');
  const [name, ...rest] = h.split('/');
  if (name === 'sandbox' || name === 'method') return { route: name, id: null };
  if (name === '' || name === 'moments') {
    const id = rest.length ? decodeURIComponent(rest.join('/')) : null;
    return { route: 'moments', id };
  }
  return { route: 'moments', id: null }; // unknown → moments
}

function start() {
  const mount = document.getElementById('view');
  const nav = document.getElementById('nav');
  let seq = 0;
  let current = null; // { host, dispose }

  const setNav = (route) => {
    for (const a of nav.querySelectorAll('a[data-r]')) {
      a.classList.toggle('is-on', a.dataset.r === route);
    }
  };

  const teardown = () => {
    if (!current) return;
    try { current.dispose?.(); } catch (err) { console.error('[dlab] dispose failed', err); }
    current.host.remove();
    current = null;
  };

  // The shell's honest fallback: the module is not there yet, say so.
  const renderStub = (host, route, err) => {
    if (err) console.error(`[dlab] view '${route}' failed to load`, err);
    const panel = document.createElement('section');
    panel.className = 'panel';
    const scrim = document.createElement('div');
    scrim.className = 'scrim';
    const t = document.createElement('div');
    t.className = 't';
    t.textContent = 'view under construction';
    const why = document.createElement('div');
    why.className = 'why';
    why.textContent = err
      ? `${route} — module not loadable yet. the shell stays honest: nothing invented in its place.`
      : `${route} — nothing rendered.`;
    scrim.append(t, why);
    panel.appendChild(scrim);
    host.replaceChildren(panel);
    return null;
  };

  async function show() {
    const { route, id } = parseHash();
    setNav(route);
    const my = ++seq;

    // previous view's dispose() before the swap — rAF loops must stop here
    teardown();
    const host = document.createElement('div');
    host.className = 'viewhost';
    mount.replaceChildren(host);
    current = { host, dispose: null };

    let mod = null;
    let loadErr = null;
    try { mod = await ROUTES[route](); } catch (err) { loadErr = err; }
    if (my !== seq) return; // route changed while loading — newer show() owns the mount

    if (!mod || typeof mod.render !== 'function') {
      current.dispose = renderStub(host, route, loadErr || new Error('no render export'));
      return;
    }

    try {
      const ctx = { theme: T };
      if (id !== null) ctx.id = id;
      const dispose = await mod.render(host, ctx);
      if (my !== seq) {
        // resolved stale: this view was already torn down — stop its loops
        if (typeof dispose === 'function') { try { dispose(); } catch { /* already down */ } }
        return;
      }
      current.dispose = typeof dispose === 'function' ? dispose : null;
    } catch (err) {
      if (my === seq) current.dispose = renderStub(host, route, err);
    }
  }

  window.addEventListener('hashchange', show);
  show();
}

if (typeof document !== 'undefined') start();
