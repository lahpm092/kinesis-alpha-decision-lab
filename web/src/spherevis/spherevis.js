// spherevis/spherevis.js — the kick field, drawn on the instrument that
// computed it.
//
// geodesic/kickfield.js scores every launch direction on an icosphere; this
// module stands that same icosphere around the kicker as a low-poly
// transparent globe. Faces are lit by score — amber where a pass lives,
// sienna where a shot does, near-nothing where the ball dies — over a faint
// rule-coloured geodesic frame. On top: a bone ring around the sweet spot
// (the level set), an amber needle at the ideal vector with an octahedron
// tip, a dashed bone great-arc for the turn from facing to ideal, and — when
// the player's accuracy is known — a vMF halo one skin further out: the
// distribution their foot actually delivers. Nothing here computes anything.
// It is given a field and draws it; a null field draws nothing at all.
//
// Local frame = the field's frame (pitch x along, y across, z up), radius in
// scene units. The caller positions and orients the group; directions map
// 1:1 to field vertices, so the ideal tip sits exactly at best.dir · r · 1.25.

import * as THREE from 'three';
import { icosphere, isoContours, greatArc, vmfWeights, kappaFromSigma }
  from '../geodesic/icosphere.js';
import { T } from '../core/theme.js';

const RING_LIFT = 1.005;     // bone sweet-spot ring rides just off the faces
const GLOW_LIFT = 1.0075;    // its amber glow twin, a hair further out
const ARC_LIFT = 1.01;       // the facing→ideal great arc
const HALO_LIFT = 1.03;      // the vMF skin
const TIP_AT = 1.25;         // ideal needle length, in radii
const ARC_N = 48;            // great-arc segments
const HALO_MAX_ALPHA = 0.18; // the halo never shouts

// Token colours pushed through THREE.Color so vertex attributes live in the
// same working colour space as every family material.
const rgbOf = (hex) => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };
const AMBER = rgbOf(T.amber);          // pass lobes
const SIENNA = rgbOf(T.sienna2);       // shot lobes — the family --sienna
const ZERO_TINT = (() => {             // dead directions: coal-bone, barely there
  const c = new THREE.Color(T.coal3).lerp(new THREE.Color(T.bone), 0.5);
  return [c.r, c.g, c.b];
})();

/**
 * @param {{radius?: number, subdiv?: number}} [opts]
 * @returns {{group: THREE.Group, sphere: object,
 *            update: (field: object|null,
 *                     opts?: {facing?: number[], sigma?: number|{az:number},
 *                             level?: number}) => void,
 *            dispose: () => void}}
 */
export function createKickSphere({ radius = 2.6, subdiv = 3 } = {}) {
  const sphere = icosphere(subdiv);
  const { verts, faces, nV, nF } = sphere;

  const group = new THREE.Group();
  group.name = 'kick-sphere';
  group.visible = false;               // nothing to say until a field arrives

  // ---- score faces: non-indexed, three duplicated verts per triangle so
  //      each face holds one flat colour — the low-poly reading.
  const facePos = new Float32Array(nF * 9);
  const faceCol = new Float32Array(nF * 12);   // rgba per corner
  {
    let o = 0;
    for (let f = 0; f < nF; f++) {
      for (let k = 0; k < 3; k++) {
        const v = verts[faces[f][k]];
        facePos[o++] = v[0] * radius;
        facePos[o++] = v[1] * radius;
        facePos[o++] = v[2] * radius;
      }
    }
  }
  const faceGeo = new THREE.BufferGeometry();
  faceGeo.setAttribute('position', new THREE.BufferAttribute(facePos, 3));
  const faceColAttr = new THREE.BufferAttribute(faceCol, 4);
  faceColAttr.setUsage(THREE.DynamicDrawUsage);
  faceGeo.setAttribute('color', faceColAttr);
  const faceMat = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, depthWrite: false,
    side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  });
  const faceMesh = new THREE.Mesh(faceGeo, faceMat);
  faceMesh.name = 'kick-faces';
  faceMesh.frustumCulled = false;
  faceMesh.renderOrder = 1;
  group.add(faceMesh);

  // ---- geodesic frame: every unique edge once, rule-coloured, quiet.
  const edgeIdx = [];
  {
    const seen = new Set();
    for (let f = 0; f < nF; f++) {
      for (let k = 0; k < 3; k++) {
        const a = faces[f][k], b = faces[f][(k + 1) % 3];
        const key = a < b ? a * 65536 + b : b * 65536 + a;
        if (!seen.has(key)) { seen.add(key); edgeIdx.push(a, b); }
      }
    }
  }
  const wirePos = new Float32Array(edgeIdx.length * 3);
  for (let i = 0; i < edgeIdx.length; i++) {
    const v = verts[edgeIdx[i]];
    wirePos[i * 3] = v[0] * radius * 1.001;
    wirePos[i * 3 + 1] = v[1] * radius * 1.001;
    wirePos[i * 3 + 2] = v[2] * radius * 1.001;
  }
  const wireGeo = new THREE.BufferGeometry();
  wireGeo.setAttribute('position', new THREE.BufferAttribute(wirePos, 3));
  const wireMat = new THREE.LineBasicMaterial({
    color: T.coalHair, transparent: true, opacity: 0.55, depthWrite: false,
  });
  const wire = new THREE.LineSegments(wireGeo, wireMat);
  wire.name = 'kick-wire';
  wire.frustumCulled = false;
  wire.renderOrder = 2;
  group.add(wire);

  // ---- sweet-spot rings: rebuilt per update (see addRing / clearRings).
  //      linewidth is capped by WebGL, so the 2px feel comes from two
  //      overlaid loops: an amber additive glow under a crisp bone line.
  const ringsGroup = new THREE.Group();
  ringsGroup.name = 'kick-rings';
  group.add(ringsGroup);
  const ringBoneMat = new THREE.LineBasicMaterial({
    color: T.bone, transparent: true, opacity: 0.9, depthWrite: false,
  });
  const ringGlowMat = new THREE.LineBasicMaterial({
    color: T.amber, transparent: true, opacity: 0.38, depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const clearRings = () => {
    for (const line of ringsGroup.children.slice()) {
      ringsGroup.remove(line);
      line.geometry.dispose();           // materials are shared, kept
    }
  };
  const addRing = (pts) => {
    if (pts.length < 2) return;
    for (const [lift, mat, order] of
         [[GLOW_LIFT, ringGlowMat, 4], [RING_LIFT, ringBoneMat, 5]]) {
      const pos = new Float32Array(pts.length * 3);
      for (let i = 0; i < pts.length; i++) {
        pos[i * 3] = pts[i][0] * radius * lift;
        pos[i * 3 + 1] = pts[i][1] * radius * lift;
        pos[i * 3 + 2] = pts[i][2] * radius * lift;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      line.renderOrder = order;
      ringsGroup.add(line);
    }
  };

  // ---- ideal vector: amber needle from the centre, small octahedron tip.
  const idealGeo = new THREE.BufferGeometry();
  idealGeo.setAttribute('position',
    new THREE.BufferAttribute(new Float32Array(6), 3));
  const idealMat = new THREE.LineBasicMaterial({
    color: T.amber, transparent: true, opacity: 0.95, depthWrite: false,
  });
  const idealLine = new THREE.Line(idealGeo, idealMat);
  idealLine.name = 'kick-ideal';
  idealLine.frustumCulled = false;
  idealLine.renderOrder = 7;
  idealLine.visible = false;
  group.add(idealLine);

  const tipGeo = new THREE.OctahedronGeometry(radius * 0.045);
  const tipMat = new THREE.MeshBasicMaterial({
    color: T.amber, transparent: true, opacity: 0.95, depthWrite: false,
  });
  const tip = new THREE.Mesh(tipGeo, tipMat);
  tip.name = 'kick-ideal-tip';
  tip.frustumCulled = false;
  tip.renderOrder = 8;
  tip.visible = false;
  group.add(tip);

  // ---- facing → ideal: the turn the player must make, dashed bone geodesic
  //      on the sphere surface. Buffers preallocated; distances by hand so no
  //      per-frame attribute churn.
  const arcPos = new Float32Array((ARC_N + 1) * 3);
  const arcDist = new Float32Array(ARC_N + 1);
  const arcGeo = new THREE.BufferGeometry();
  const arcPosAttr = new THREE.BufferAttribute(arcPos, 3);
  arcPosAttr.setUsage(THREE.DynamicDrawUsage);
  arcGeo.setAttribute('position', arcPosAttr);
  const arcDistAttr = new THREE.BufferAttribute(arcDist, 1);
  arcDistAttr.setUsage(THREE.DynamicDrawUsage);
  arcGeo.setAttribute('lineDistance', arcDistAttr);
  const arcMat = new THREE.LineDashedMaterial({
    color: T.bone, transparent: true, opacity: 0.7, depthWrite: false,
    dashSize: radius * 0.07, gapSize: radius * 0.05,
  });
  const arc = new THREE.Line(arcGeo, arcMat);
  arc.name = 'kick-arc';
  arc.frustumCulled = false;
  arc.renderOrder = 6;
  arc.visible = false;
  group.add(arc);

  // ---- vMF halo: the same grid one skin out, indexed and smooth-shaded so
  //      the player's dispersion reads as a glow, not as facets. Amber is
  //      baked; only alpha moves.
  const haloPos = new Float32Array(nV * 3);
  for (let i = 0; i < nV; i++) {
    haloPos[i * 3] = verts[i][0] * radius * HALO_LIFT;
    haloPos[i * 3 + 1] = verts[i][1] * radius * HALO_LIFT;
    haloPos[i * 3 + 2] = verts[i][2] * radius * HALO_LIFT;
  }
  const haloIndex = new Uint32Array(nF * 3);
  for (let f = 0; f < nF; f++) {
    haloIndex[f * 3] = faces[f][0];
    haloIndex[f * 3 + 1] = faces[f][1];
    haloIndex[f * 3 + 2] = faces[f][2];
  }
  const haloCol = new Float32Array(nV * 4);
  for (let i = 0; i < nV; i++) {
    haloCol[i * 4] = AMBER[0];
    haloCol[i * 4 + 1] = AMBER[1];
    haloCol[i * 4 + 2] = AMBER[2];
    haloCol[i * 4 + 3] = 0;
  }
  const haloGeo = new THREE.BufferGeometry();
  haloGeo.setIndex(new THREE.BufferAttribute(haloIndex, 1));
  haloGeo.setAttribute('position', new THREE.BufferAttribute(haloPos, 3));
  const haloColAttr = new THREE.BufferAttribute(haloCol, 4);
  haloColAttr.setUsage(THREE.DynamicDrawUsage);
  haloGeo.setAttribute('color', haloColAttr);
  const haloMat = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, depthWrite: false,
    side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  });
  const halo = new THREE.Mesh(haloGeo, haloMat);
  halo.name = 'kick-halo';
  halo.frustumCulled = false;
  halo.renderOrder = 3;
  halo.visible = false;
  group.add(halo);

  // ---- scratch, reused every update
  const scoreBuf = new Float32Array(nV);
  const facingBuf = [1, 0, 0];
  const dirBuf = [1, 0, 0];

  let disposed = false;

  const hideAll = () => {
    group.visible = false;
    idealLine.visible = false;
    tip.visible = false;
    arc.visible = false;
    halo.visible = false;
    clearRings();
  };

  /**
   * Recolour the faces, rebuild the sweet-spot rings, move the ideal needle
   * and arc, refresh the halo. field = null hides the whole instrument.
   *
   * @param {object|null} field  kickField() result on the same subdiv grid
   * @param {{facing?: number[], sigma?: number|{az: number}, level?: number}}
   *        [opts] facing: unit vector, default [1,0,0]; sigma: aim dispersion
   *        (radians) for the vMF halo; level: sweet-spot fraction of max.
   */
  function update(field, opts = {}) {
    if (disposed) return;
    if (!field || !field.score || field.score.length !== nV) { hideAll(); return; }
    group.visible = true;

    // -- sanitise once: everything downstream sees finite 0..1, never NaN
    let maxScore = 0;
    for (let i = 0; i < nV; i++) {
      let s = field.score[i];
      s = Number.isFinite(s) ? (s < 0 ? 0 : s > 1 ? 1 : s) : 0;
      scoreBuf[i] = s;
      if (s > maxScore) maxScore = s;
    }

    // -- faces: per face, the max of its three vertices carries the colour
    const outcome = field.outcome || null;
    let o = 0;
    for (let f = 0; f < nF; f++) {
      const fa = faces[f];
      let s = scoreBuf[fa[0]], vi = fa[0];
      if (scoreBuf[fa[1]] > s) { s = scoreBuf[fa[1]]; vi = fa[1]; }
      if (scoreBuf[fa[2]] > s) { s = scoreBuf[fa[2]]; vi = fa[2]; }
      const rgb = s <= 1e-4 ? ZERO_TINT
        : (outcome && outcome[vi] === 2 ? SIENNA : AMBER);
      const a = 0.05 + 0.55 * s;
      for (let k = 0; k < 3; k++) {
        faceCol[o++] = rgb[0];
        faceCol[o++] = rgb[1];
        faceCol[o++] = rgb[2];
        faceCol[o++] = a;
      }
    }
    faceColAttr.needsUpdate = true;

    // -- sweet-spot rings at level · max
    clearRings();
    const level = opts.level ?? 0.7;
    if (Number.isFinite(level) && level > 0 && maxScore > 1e-6) {
      const iso = isoContours(sphere, scoreBuf, level * maxScore);
      for (const line of iso) addRing(line);
    }

    // -- ideal vector + facing arc
    const best = field.best;
    const bd = best && best.dir;
    const bdOk = bd && Number.isFinite(bd[0]) && Number.isFinite(bd[1]) &&
      Number.isFinite(bd[2]) && Math.hypot(bd[0], bd[1], bd[2]) > 1e-6;
    if (bdOk) {
      const pos = idealGeo.attributes.position.array;
      pos[0] = 0; pos[1] = 0; pos[2] = 0;
      pos[3] = bd[0] * radius * TIP_AT;
      pos[4] = bd[1] * radius * TIP_AT;
      pos[5] = bd[2] * radius * TIP_AT;
      idealGeo.attributes.position.needsUpdate = true;
      idealLine.visible = true;
      tip.position.set(bd[0] * radius * TIP_AT,
                       bd[1] * radius * TIP_AT,
                       bd[2] * radius * TIP_AT);
      tip.visible = true;

      // facing, defensively normalised; a degenerate facing falls back to +x
      const fIn = opts.facing;
      let fx = fIn ? fIn[0] : 1, fy = fIn ? fIn[1] : 0, fz = fIn ? fIn[2] : 0;
      let fl = Math.hypot(fx, fy, fz);
      if (!Number.isFinite(fl) || fl < 1e-9) { fx = 1; fy = 0; fz = 0; fl = 1; }
      facingBuf[0] = fx / fl; facingBuf[1] = fy / fl; facingBuf[2] = fz / fl;
      const bl = Math.hypot(bd[0], bd[1], bd[2]);
      dirBuf[0] = bd[0] / bl; dirBuf[1] = bd[1] / bl; dirBuf[2] = bd[2] / bl;
      const cosTurn = facingBuf[0] * dirBuf[0] + facingBuf[1] * dirBuf[1] +
        facingBuf[2] * dirBuf[2];
      if (cosTurn < 1 - 1e-7) {          // no arc for no turn
        const pts = greatArc(facingBuf, dirBuf, ARC_N);
        let d = 0;
        for (let i = 0; i <= ARC_N; i++) {
          const p = pts[i];
          arcPos[i * 3] = p[0] * radius * ARC_LIFT;
          arcPos[i * 3 + 1] = p[1] * radius * ARC_LIFT;
          arcPos[i * 3 + 2] = p[2] * radius * ARC_LIFT;
          if (i > 0) {
            d += Math.hypot(arcPos[i * 3] - arcPos[(i - 1) * 3],
                            arcPos[i * 3 + 1] - arcPos[(i - 1) * 3 + 1],
                            arcPos[i * 3 + 2] - arcPos[(i - 1) * 3 + 2]);
          }
          arcDist[i] = d;
        }
        arcPosAttr.needsUpdate = true;
        arcDistAttr.needsUpdate = true;
        arc.visible = true;
      } else {
        arc.visible = false;
      }
    } else {
      idealLine.visible = false;
      tip.visible = false;
      arc.visible = false;
    }

    // -- vMF halo: what this player's foot delivers of the field
    const sig = opts.sigma;
    const sigmaAz = typeof sig === 'number' ? sig : (sig && sig.az);
    if (bdOk && Number.isFinite(sigmaAz) && sigmaAz > 0) {
      const w = vmfWeights(sphere, dirBuf, kappaFromSigma(sigmaAz));
      let wmax = 0;
      for (let i = 0; i < nV; i++) if (w[i] > wmax) wmax = w[i];
      for (let i = 0; i < nV; i++) {
        haloCol[i * 4 + 3] = wmax > 0 ? HALO_MAX_ALPHA * (w[i] / wmax) : 0;
      }
      haloColAttr.needsUpdate = true;
      halo.visible = true;
    } else {
      halo.visible = false;
    }
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    clearRings();
    faceGeo.dispose(); wireGeo.dispose(); idealGeo.dispose();
    tipGeo.dispose(); arcGeo.dispose(); haloGeo.dispose();
    faceMat.dispose(); wireMat.dispose(); ringBoneMat.dispose();
    ringGlowMat.dispose(); idealMat.dispose(); tipMat.dispose();
    arcMat.dispose(); haloMat.dispose();
    group.clear();
    group.visible = false;
  }

  return { group, sphere, update, dispose };
}
