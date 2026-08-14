// core/ui.js — tiny DOM + format helpers shared by every view.
//
// The honesty rule lives here too: a null is an em dash, never NaN, never a
// silent zero. Formatters return the dash for null/undefined/non-finite input.

/** The one way this app writes an absent value. */
export const emDash = '—';

/**
 * el('div', 'panel', kid, kid, ...) — build an element.
 *   - cls: class string ('' or null for none)
 *   - kids: strings become text nodes; Nodes append; arrays flatten;
 *           null / undefined / false are skipped; a plain object sets
 *           attributes ({ 'data-r': 'moments', title: '...' }).
 */
export function el(tag, cls, ...kids) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  appendKids(node, kids);
  return node;
}

/** frag(...kids) — a DocumentFragment from the same kid grammar as el(). */
export function frag(...kids) {
  const f = document.createDocumentFragment();
  appendKids(f, kids);
  return f;
}

function appendKids(node, kids) {
  for (const kid of kids) {
    if (kid === null || kid === undefined || kid === false) continue;
    if (Array.isArray(kid)) { appendKids(node, kid); continue; }
    if (typeof kid === 'string' || typeof kid === 'number') {
      node.appendChild(document.createTextNode(String(kid)));
    } else if (kid instanceof Node) {
      node.appendChild(kid);
    } else if (typeof kid === 'object' && node instanceof Element) {
      for (const [k, v] of Object.entries(kid)) {
        if (v === null || v === undefined || v === false) continue;
        node.setAttribute(k, String(v));
      }
    }
  }
}

const finite = (v) => typeof v === 'number' && Number.isFinite(v);

/** metres: fmtM(23.4) → '23.4 m'; null → em dash. */
export function fmtM(v, digits = 1) {
  return finite(v) ? `${v.toFixed(digits)} m` : emDash;
}

/** probability 0..1 as a percentage: fmtP(0.372) → '37.2%'; null → em dash. */
export function fmtP(v, digits = 1) {
  return finite(v) ? `${(100 * v).toFixed(digits)}%` : emDash;
}

/** bare number with fixed digits; null → em dash. */
export function fmtN(v, digits = 2) {
  return finite(v) ? v.toFixed(digits) : emDash;
}
