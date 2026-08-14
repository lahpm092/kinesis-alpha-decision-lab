// tests/spherevis.selftest.mjs — the drawing, held to account without a
// screen. three.js builds its scene graph headless; every buffer the sphere
// visual writes is inspected here before a renderer ever sees it.
// Run: node web/tests/spherevis.selftest.mjs
import * as THREE from 'three';
import { icosphere, dot3 } from '../src/geodesic/icosphere.js';
import { kickField } from '../src/geodesic/kickfield.js';
import { createKickSphere } from '../src/spherevis/spherevis.js';
import { T } from '../src/core/theme.js';

let n = 0, failed = 0;
const ok = (cond, msg) => {
  n++;
  if (!cond) { failed++; console.error('  FAIL:', msg); }
};
const near = (a, b, tol, msg) => ok(Math.abs(a - b) <= tol,
  `${msg} (got ${a}, want ${b} ±${tol})`);

const rgbOf = (hex) => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };
const AMBER = rgbOf(T.amber);
const SIENNA = rgbOf(T.sienna2);

const RADIUS = 2.6;
const GOAL = { x: 52.5, y: 34, halfWidth: 3.66, height: 2.44 };
const S2 = icosphere(2);

// ------------------------------------------------------------- construction
{
  const ks = createKickSphere();               // defaults: radius 2.6, subdiv 3
  ok(ks.group instanceof THREE.Group, 'group is a THREE.Group');
  ok(ks.group.visible === false, 'a sphere with no field draws nothing');
  const faces = ks.group.getObjectByName('kick-faces');
  ok(!!faces, 'face mesh exists');
  ok(faces.geometry.attributes.position.count === 1280 * 3,
    'subdiv 3 faces are duplicated per triangle (1280 × 3 corners)');
  ok(faces.geometry.attributes.color.itemSize === 4,
    'face colours carry alpha (itemSize 4)');
  ok(faces.material.blending === THREE.AdditiveBlending &&
     faces.material.transparent && !faces.material.depthWrite &&
     faces.material.side === THREE.DoubleSide,
    'face material: additive, transparent, no depth write, double-sided');
  ok(!!ks.group.getObjectByName('kick-wire'), 'geodesic wireframe exists');
  ks.dispose();
  ok(ks.group.children.length === 0, 'dispose leaves no children');
}

// The working instrument for the rest of the test: subdiv 2 to keep the
// synthetic kickField cheap; topology identical by construction.
const ks = createKickSphere({ radius: RADIUS, subdiv: 2 });
const faceMesh = ks.group.getObjectByName('kick-faces');
const rings = ks.group.getObjectByName('kick-rings');
const idealLine = ks.group.getObjectByName('kick-ideal');
const tip = ks.group.getObjectByName('kick-ideal-tip');
const arc = ks.group.getObjectByName('kick-arc');
const halo = ks.group.getObjectByName('kick-halo');

// ---------------------------------------------------- shot field, full dress
const shotField = kickField(S2, {
  from: [40.5, 34], players: [], kickerTeam: 'A',
  speed: 26, goal: GOAL, mode: 'shot',
});
ks.update(shotField, { facing: [0, 1, 0], sigma: { az: 0.09 }, level: 0.7 });
ok(ks.group.visible === true, 'a field makes the sphere visible');

// -- face colours: finite, and they vary
{
  const col = faceMesh.geometry.attributes.color.array;
  let nan = false, aMin = Infinity, aMax = -Infinity;
  for (let i = 0; i < col.length; i++) {
    if (!Number.isFinite(col[i])) nan = true;
    if (i % 4 === 3) { aMin = Math.min(aMin, col[i]); aMax = Math.max(aMax, col[i]); }
  }
  ok(!nan, 'no NaN anywhere in the face colour attribute');
  near(aMin, 0.05, 1e-6, 'dead directions sit at the 0.05 floor');
  ok(aMax > 0.4, `the shot lobe glows (max alpha ${aMax.toFixed(3)})`);
  ok(aMax - aMin > 0.2, 'the colour field varies');
  // the brightest face of an open-goal SHOT field is sienna
  let bi = 3;
  for (let i = 3; i < col.length; i += 4) if (col[i] > col[bi]) bi = i;
  const base = bi - 3;
  near(col[base], SIENNA[0], 1e-6, 'shot lobe R is sienna');
  near(col[base + 1], SIENNA[1], 1e-6, 'shot lobe G is sienna');
  near(col[base + 2], SIENNA[2], 1e-6, 'shot lobe B is sienna');
}

// -- sweet-spot rings: present, paired, riding just off the surface
{
  ok(rings.children.length > 0, 'level set given → ring lines exist');
  ok(rings.children.length % 2 === 0, 'rings come as glow + bone pairs');
  let rMin = Infinity, rMax = -Infinity;
  for (const line of rings.children) {
    const p = line.geometry.attributes.position.array;
    for (let i = 0; i < p.length; i += 3) {
      const r = Math.hypot(p[i], p[i + 1], p[i + 2]);
      rMin = Math.min(rMin, r); rMax = Math.max(rMax, r);
    }
  }
  ok(rMin > RADIUS * 1.003 && rMax < RADIUS * 1.010,
    `rings sit slightly above the surface (${rMin.toFixed(4)}..${rMax.toFixed(4)})`);
}

// -- ideal vector: needle + tip exactly at best.dir · r · 1.25
{
  const bd = shotField.best.dir;
  ok(idealLine.visible && tip.visible, 'ideal needle and tip are shown');
  near(tip.position.x, bd[0] * RADIUS * 1.25, 1e-6, 'tip x at best.dir·r·1.25');
  near(tip.position.y, bd[1] * RADIUS * 1.25, 1e-6, 'tip y at best.dir·r·1.25');
  near(tip.position.z, bd[2] * RADIUS * 1.25, 1e-6, 'tip z at best.dir·r·1.25');
  const lp = idealLine.geometry.attributes.position.array;
  ok(lp[0] === 0 && lp[1] === 0 && lp[2] === 0, 'needle starts at the centre');
  near(lp[3], bd[0] * RADIUS * 1.25, 1e-6, 'needle ends at the tip');
  ok(tip.geometry instanceof THREE.OctahedronGeometry, 'tip is an octahedron');
}

// -- facing arc: dashed bone geodesic from facing to best.dir on the surface
{
  ok(arc.visible, 'facing ≠ ideal → the turn arc is shown');
  ok(arc.material instanceof THREE.LineDashedMaterial, 'the arc is dashed');
  ok(!!arc.geometry.attributes.lineDistance, 'dash distances are set');
  const p = arc.geometry.attributes.position.array;
  const last = p.length - 3;
  near(p[0], 0 * RADIUS * 1.01, 1e-6, 'arc starts at facing (x)');
  near(p[1], 1 * RADIUS * 1.01, 1e-6, 'arc starts at facing (y)');
  const bd = shotField.best.dir;
  near(p[last], bd[0] * RADIUS * 1.01, 1e-5, 'arc ends at best.dir (x)');
  near(p[last + 1], bd[1] * RADIUS * 1.01, 1e-5, 'arc ends at best.dir (y)');
  near(p[last + 2], bd[2] * RADIUS * 1.01, 1e-5, 'arc ends at best.dir (z)');
  const d = arc.geometry.attributes.lineDistance.array;
  ok(d[0] === 0 && d[d.length - 1] > 0, 'dash distances accumulate');
  let mono = true;
  for (let i = 1; i < d.length; i++) if (d[i] < d[i - 1]) mono = false;
  ok(mono, 'dash distances are monotone');
}

// -- vMF halo: peaks at the aim, capped at 0.18, follows vmfWeights
{
  ok(halo.visible, 'sigma given → halo is shown');
  const col = halo.geometry.attributes.color.array;
  const bd = shotField.best.dir;
  let aMaxI = 0, dMaxI = 0, nan = false;
  for (let i = 0; i < S2.nV; i++) {
    if (!Number.isFinite(col[i * 4 + 3])) nan = true;
    if (col[i * 4 + 3] > col[aMaxI * 4 + 3]) aMaxI = i;
    if (dot3(S2.verts[i], bd) > dot3(S2.verts[dMaxI], bd)) dMaxI = i;
  }
  ok(!nan, 'no NaN in the halo colour attribute');
  ok(aMaxI === dMaxI, 'halo alpha peaks at the vertex nearest the aim');
  near(col[aMaxI * 4 + 3], 0.18, 1e-3, 'halo max alpha is 0.18');
  near(col[aMaxI * 4], AMBER[0], 1e-6, 'the halo is amber');
  const p = halo.geometry.attributes.position.array;
  near(Math.hypot(p[0], p[1], p[2]), RADIUS * 1.03, 1e-6,
    'halo skin sits at r·1.03');
}

// ------------------------------------------------ pass field colours amber
{
  const mate = { id: 7, team: 'A', p: [32, 30], v: [0, 6],
                 vmax: 8, accel: 4.5, reach: 0.9 };
  const passField = kickField(S2, {
    from: [20, 30], players: [mate], kickerTeam: 'A', speed: 18, mode: 'pass',
  });
  ok(passField.best && passField.best.outcome === 1, 'sanity: field is a pass');
  ks.update(passField, {});                     // defaults: level 0.7, no sigma
  const col = faceMesh.geometry.attributes.color.array;
  let bi = 3;
  for (let i = 3; i < col.length; i += 4) if (col[i] > col[bi]) bi = i;
  near(col[bi - 3], AMBER[0], 1e-6, 'pass lobe R is amber');
  near(col[bi - 2], AMBER[1], 1e-6, 'pass lobe G is amber');
  near(col[bi - 1], AMBER[2], 1e-6, 'pass lobe B is amber');
  ok(rings.children.length > 0, 'default level 0.7 still draws rings');
  ok(!halo.visible, 'no sigma → no halo');
  ok(idealLine.visible && arc.visible, 'ideal + default-facing arc drawn');
}

// -------------------------------------------------------- null hides it all
{
  ks.update(null);
  ok(ks.group.visible === false, 'field = null hides the sphere');
  ok(rings.children.length === 0, 'field = null clears the rings');
  ok(!idealLine.visible && !tip.visible && !arc.visible && !halo.visible,
    'field = null hides needle, arc and halo');
  // and the instrument comes straight back
  ks.update(shotField, { sigma: 0.12 });        // bare-number sigma accepted
  ok(ks.group.visible === true, 'the sphere returns with the next field');
  ok(halo.visible, 'bare-number sigma also raises the halo');
}

// -------------------------------------------- update is allocation-light-ish
{
  const t0 = performance.now();
  for (let i = 0; i < 20; i++) {
    ks.update(shotField, { facing: [0, 1, 0], sigma: { az: 0.09 }, level: 0.7 });
  }
  const ms = performance.now() - t0;
  ok(ms < 250, `20 full updates in ${ms.toFixed(1)} ms (< 250)`);
}

// ------------------------------------------------------------------ dispose
{
  ks.dispose();
  ok(ks.group.children.length === 0, 'dispose leaves no children');
  ks.update(shotField, {});                     // must be a harmless no-op
  ok(ks.group.children.length === 0 && ks.group.visible === false,
    'update after dispose stays dead');
  ks.dispose();                                 // idempotent
  ok(true, 'double dispose does not throw');
}

console.log(failed
  ? `spherevis selftest: ${failed} of ${n} checks FAILED`
  : `spherevis selftest: ${n} checks green`);
process.exit(failed ? 1 : 0);
