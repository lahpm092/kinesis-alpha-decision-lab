// geodesic/icosphere.js — the low-poly sphere as an instrument.
//
// The transparent sphere drawn around the ball carrier is not decoration: its
// vertices are the quadrature grid on which every kick direction is scored,
// its faces are the cells of the integral that turns a score field into a
// probability, and the geodesic rings drawn on it are iso-contours of that
// field extracted from these same triangles. One mesh, three readings.
//
// Everything here is pure geometry on the unit sphere: no three.js, no DOM.
// Directions use the pitch frame of kernel/rules.js: x along the pitch,
// y across, z up from the turf.

// ---------------------------------------------------------------------------
// mesh

const PHI = (1 + Math.sqrt(5)) / 2;

// The twelve vertices of the icosahedron, unnormalised.
const ICO_V = [
  [-1, PHI, 0], [1, PHI, 0], [-1, -PHI, 0], [1, -PHI, 0],
  [0, -1, PHI], [0, 1, PHI], [0, -1, -PHI], [0, 1, -PHI],
  [PHI, 0, -1], [PHI, 0, 1], [-PHI, 0, -1], [-PHI, 0, 1],
];
const ICO_F = [
  [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
];

const norm3 = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};

/**
 * Geodesic icosphere. subdiv 0 → 12 verts / 20 faces; each level quadruples
 * the faces: subdiv 2 → 162/320, subdiv 3 → 642/1280.
 *
 * @returns {{verts: number[][], faces: number[][], areas: Float64Array,
 *            nV: number, nF: number}}
 *   verts are unit vectors; areas are per-VERTEX weights (one third of each
 *   incident face's area) that sum to the sphere's total polyhedral area —
 *   the quadrature weights for integrals over the sphere.
 */
export function icosphere(subdiv = 3) {
  let verts = ICO_V.map(norm3);
  let faces = ICO_F.map((f) => f.slice());
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const mid = (a, b) => {
      const key = a < b ? a * 65536 + b : b * 65536 + a;
      let m = midCache.get(key);
      if (m === undefined) {
        m = verts.length;
        verts.push(norm3([
          verts[a][0] + verts[b][0],
          verts[a][1] + verts[b][1],
          verts[a][2] + verts[b][2],
        ]));
        midCache.set(key, m);
      }
      return m;
    };
    const next = [];
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = next;
  }
  const areas = new Float64Array(verts.length);
  for (const [a, b, c] of faces) {
    const A = verts[a], B = verts[b], C = verts[c];
    const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
    const vx = C[0] - A[0], vy = C[1] - A[1], vz = C[2] - A[2];
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    const area = Math.hypot(cx, cy, cz) / 2;
    areas[a] += area / 3; areas[b] += area / 3; areas[c] += area / 3;
  }
  return { verts, faces, areas, nV: verts.length, nF: faces.length };
}

// ---------------------------------------------------------------------------
// arcs

export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Spherical interpolation between unit vectors. */
export function slerp(a, b, t) {
  let d = dot3(a, b);
  d = d < -1 ? -1 : d > 1 ? 1 : d;
  const th = Math.acos(d);
  if (th < 1e-6) return [a[0], a[1], a[2]];
  const s = Math.sin(th);
  const wa = Math.sin((1 - t) * th) / s;
  const wb = Math.sin(t * th) / s;
  return [a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb];
}

/** The geodesic from a to b as n+1 points on the unit sphere. */
export function greatArc(a, b, n = 24) {
  const out = [];
  for (let i = 0; i <= n; i++) out.push(slerp(a, b, i / n));
  return out;
}

/** Angle between two unit vectors, radians. */
export function angleBetween(a, b) {
  const d = dot3(a, b);
  return Math.acos(d < -1 ? -1 : d > 1 ? 1 : d);
}

// ---------------------------------------------------------------------------
// iso-contours
//
// Marching triangles on the icosphere: for a scalar per vertex and a level,
// every face whose values straddle the level contributes one segment whose
// endpoints are linear interpolations along the crossing edges, re-projected
// to the sphere. Segments are then chained into closed (or, at numerical
// worst, open) polylines by matching shared edge keys — a contour of a
// continuous field on a closed surface has no boundary, so loops are the
// expected case and the selftest asserts them.

/**
 * @param {{verts, faces}} sphere
 * @param {ArrayLike<number>} values per-vertex scalars
 * @param {number} level
 * @returns {number[][][]} array of polylines; each polyline is unit vectors
 */
export function isoContours(sphere, values, level) {
  const { verts, faces } = sphere;
  const cut = (a, b) => {
    const va = values[a], vb = values[b];
    const t = (level - va) / (vb - va);
    const A = verts[a], B = verts[b];
    return norm3([
      A[0] + t * (B[0] - A[0]),
      A[1] + t * (B[1] - A[1]),
      A[2] + t * (B[2] - A[2]),
    ]);
  };
  const ekey = (a, b) => (a < b ? a * 65536 + b : b * 65536 + a);

  // Each straddled face yields a segment between two cut edges.
  const segs = [];                 // {ka, kb, pa, pb}
  for (const [a, b, c] of faces) {
    const sa = values[a] >= level, sb = values[b] >= level, sc = values[c] >= level;
    if (sa === sb && sb === sc) continue;
    const cross = [];
    if (sa !== sb) cross.push([a, b]);
    if (sb !== sc) cross.push([b, c]);
    if (sc !== sa) cross.push([c, a]);
    if (cross.length !== 2) continue;
    segs.push({
      ka: ekey(cross[0][0], cross[0][1]), pa: cut(cross[0][0], cross[0][1]),
      kb: ekey(cross[1][0], cross[1][1]), pb: cut(cross[1][0], cross[1][1]),
    });
  }

  // Chain: an edge key appears in exactly two faces, so each key links two
  // segments; walk until the loop closes or the chain dead-ends.
  const byKey = new Map();
  segs.forEach((s, i) => {
    for (const k of [s.ka, s.kb]) {
      let l = byKey.get(k);
      if (!l) byKey.set(k, (l = []));
      l.push(i);
    }
  });
  const used = new Uint8Array(segs.length);
  const lines = [];
  for (let start = 0; start < segs.length; start++) {
    if (used[start]) continue;
    used[start] = 1;
    const line = [segs[start].pa, segs[start].pb];
    let key = segs[start].kb;
    const first = segs[start].ka;
    for (;;) {
      const cands = (byKey.get(key) || []).filter((i) => !used[i]);
      if (!cands.length) break;
      const i = cands[0];
      used[i] = 1;
      const s = segs[i];
      if (s.ka === key) { line.push(s.pb); key = s.kb; }
      else { line.push(s.pa); key = s.ka; }
      if (key === first) { line.push(line[0]); break; }
    }
    lines.push(line);
  }
  return lines;
}

// ---------------------------------------------------------------------------
// von Mises–Fisher
//
// A player's accuracy is a distribution over the sphere of release directions:
// vMF with mean = where they aim and κ = how good their foot is. For the small
// σ regime a footballer lives in, κ ≈ 1/σ² links it to the kernel's measured
// aim_sigma. Weights are evaluated on the icosphere grid and always used as
// ratios against the same grid, so the (κ / 4π sinh κ) normaliser cancels and
// is never computed — which also keeps κ > 700 from overflowing.

export const kappaFromSigma = (sigma) => 1 / Math.max(1e-6, sigma * sigma);

/**
 * Relative vMF weights at each vertex for mean direction mu (unit vector).
 * Normalised so that Σ w_i · area_i = 1 over the grid: a proper density
 * against the vertex quadrature weights.
 */
export function vmfWeights(sphere, mu, kappa) {
  const { verts, areas, nV } = sphere;
  const w = new Float64Array(nV);
  let mass = 0;
  for (let i = 0; i < nV; i++) {
    // exp(κ(d−1)) instead of exp(κd): same ratios, no overflow at κ ~ 1e4.
    w[i] = Math.exp(kappa * (dot3(verts[i], mu) - 1));
    mass += w[i] * areas[i];
  }
  if (mass > 0) for (let i = 0; i < nV; i++) w[i] /= mass;
  return w;
}

/**
 * ∫ f · vMF(μ) over the sphere, on the grid: the probability-weighted value
 * of a scalar field seen through a player's dispersion.
 */
export function vmfIntegrate(sphere, values, w) {
  const { areas, nV } = sphere;
  let acc = 0;
  for (let i = 0; i < nV; i++) acc += values[i] * w[i] * areas[i];
  return acc;
}
