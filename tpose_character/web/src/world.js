import * as THREE from 'three';

const rnd = (s => () => (s = (s * 16807) % 2147483647) / 2147483647)(20251);
const mat = (c, o = {}) => new THREE.MeshLambertMaterial({ color: c, flatShading: true, ...o });

function canvasTex(size, draw, repeat) {
  const c = document.createElement('canvas'); c.width = c.height = size; draw(c.getContext('2d'), size);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat, repeat); t.anisotropy = 8; return t;
}

// Colliders: boxes {x0,x1,z0,z1,y0,y1} (walk on top, blocked at the sides) and circles {x,z,r}
export function buildWorld(scene) {
  const boxes = [], circles = [], solids = [], occluders = [], SIZE = 34; let group = null;
  const add = (g, m, x, y, z, cast = true) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = cast; o.receiveShadow = true; scene.add(o); if (group) group.push(o); return o; };
  const prop = (x, z, r, make) => { group = []; make(); occluders.push({ x, z, r, meshes: group.map(m => [m, m.material]), ghost: false }); group = null; };
  const box = (w, h, d, m, x, y, z, collide = true) => {
    const o = add(new THREE.BoxGeometry(w, h, d), m, x, y + h / 2, z); solids.push(o);
    if (collide) boxes.push({ x0: x - w / 2, x1: x + w / 2, z0: z - d / 2, z1: z + d / 2, y0: y, y1: y + h }); return o;
  };
  const grass = canvasTex(256, (g, s) => { g.fillStyle = '#7fa650'; g.fillRect(0, 0, s, s); for (let i = 0; i < 2600; i++) { g.fillStyle = ['#749b47', '#8bb25a', '#6d9443', '#93b962'][i & 3]; g.fillRect(rnd() * s, rnd() * s, 2, 3 + rnd() * 4); } }, 26);
  const paving = canvasTex(256, (g, s) => { g.fillStyle = '#a89a80'; g.fillRect(0, 0, s, s); for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) { const v = 196 + rnd() * 22 | 0; g.fillStyle = `rgb(${v},${v - 14},${v - 40})`; g.fillRect(x * 64 + 2 - (y & 1) * 32, y * 64 + 2, 60, 60); if (x === 3 && y & 1) g.fillRect(226, y * 64 + 2, 60, 60); } }, 1);
  const ground = add(new THREE.PlaneGeometry(160, 160).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ map: grass }), 0, 0, 0, false);
  const path = (w, d, x, z, y) => { const t = paving.clone(); t.repeat.set(w / 2.4, d / 2.4); add(new THREE.PlaneGeometry(w, d).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ map: t }), x, y, z, false); };
  path(3.2, 40, 0, 2, .012); path(26, 2.6, 0, 5, .018); path(9, 9, 0, 5, .024);

  // --- sala (Thai open pavilion) at the end of the path
  const cream = mat(0xe9dcc0), teak = mat(0x7a4526), red = mat(0xa8442c), green = mat(0x3f6b46), gold = mat(0xd9a63a);
  const sz = -13; box(9, .35, 7, cream, 0, 0, sz); box(8, .35, 6, cream, 0, .35, sz); box(3, .35, .9, cream, 0, 0, sz + 3.9);
  for (const x of [-3.4, 0, 3.4]) for (const z of [-2.4, 2.4]) { if (x === 0 && z > 0) continue; box(.34, 3, .34, teak, x, .7, sz + z); add(new THREE.BoxGeometry(.52, .2, .52), gold, x, .8, sz + z); add(new THREE.BoxGeometry(.52, .2, .52), gold, x, 3.6, sz + z); }
  const gable = (w, h, d, y, m) => { const s = new THREE.Shape([new THREE.Vector2(-d / 2, 0), new THREE.Vector2(-d * .27, h * .36), new THREE.Vector2(0, h), new THREE.Vector2(d * .27, h * .36), new THREE.Vector2(d / 2, 0)]); const o = add(new THREE.ExtrudeGeometry(s, { depth: w, bevelEnabled: false }).translate(0, 0, -w / 2).rotateY(Math.PI / 2), m, 0, y, sz); solids.push(o); };
  gable(9.6, 2.7, 7.8, 3.65, green); gable(9.0, 2.7, 6.9, 3.95, red); gable(6.4, 2.6, 5.6, 4.75, green); gable(5.9, 2.6, 4.9, 5.0, red);
  for (const [x, y] of [[4.6, 6.6], [-4.6, 6.6], [3.0, 7.55], [-3.0, 7.55]]) { const c = add(new THREE.ConeGeometry(.13, 1.1, 5), gold, x, y + .4, sz); c.rotation.z = -Math.sign(x) * .35; }
  box(2.2, .45, .7, teak, 0, .7, sz - 1.7);

  // --- things to jump on
  const crate = canvasTex(128, (g, s) => { g.fillStyle = '#b98148'; g.fillRect(0, 0, s, s); g.strokeStyle = '#7e5228'; g.lineWidth = 12; g.strokeRect(6, 6, s - 12, s - 12); g.lineWidth = 8; g.beginPath(); g.moveTo(8, 8); g.lineTo(s - 8, s - 8); g.stroke(); }, 1);
  const cm = new THREE.MeshLambertMaterial({ map: crate });
  for (const [x, z, h] of [[8, 4, .6], [9.3, 4, 1.2], [10.6, 4.2, 1.8], [10.7, 6, 2.4]]) box(1.25, h, 1.25, cm, x, 0, z);
  for (let i = 0; i < 6; i++) box(1.8, .22 * (i + 1), .7, cream, -9, 0, 9 - i * .7); box(3.4, 1.32, 3, cream, -9, 0, 3.4);

  // --- lotus pond
  add(new THREE.CylinderGeometry(2.7, 2.8, .45, 28), cream, 9, .225, -5); add(new THREE.CircleGeometry(2.35, 28).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: 0x3f8f98 }), 9, .46, -5, false); circles.push({ x: 9, z: -5, r: 2.8 });
  for (let i = 0; i < 9; i++) { const a = i * 2.4, r = .5 + (i * .37) % 1.5; add(new THREE.CylinderGeometry(.3, .3, .03, 9), mat(0x4d8a45), 9 + Math.cos(a) * r, .49, -5 + Math.sin(a) * r, false); if (i % 3 === 0) add(new THREE.ConeGeometry(.13, .28, 6), mat(0xe99ab8), 9 + Math.cos(a) * r, .64, -5 + Math.sin(a) * r); }

  // --- trees and lanterns
  const leaf = [mat(0x5c8a3c), mat(0x6f9d47), mat(0x4e7a37)];
  const tree = (x, z, s) => { prop(x, z, 1.35 * s, () => { add(new THREE.CylinderGeometry(.16 * s, .27 * s, 2 * s, 7), teak, x, s, z); for (let i = 0; i < 3; i++) add(new THREE.IcosahedronGeometry((1.25 - i * .22) * s, 1), leaf[i], x + (rnd() - .5) * .8 * s, (2.3 + i * .75) * s, z + (rnd() - .5) * .8 * s); }); circles.push({ x, z, r: .32 * s }); };
  for (const [x, z, s] of [[-7, -4, 1.2], [-12, -9, 1.5], [7, -14, 1.3], [14, -11, 1.6], [15, 2, 1.2], [13, 12, 1.5], [5, 14, 1.1], [-6, 15, 1.4], [-15, 11, 1.6], [-16, 0, 1.3], [-9, -18, 1.7], [18, -20, 1.8]]) tree(x, z, s);
  for (let i = 0; i < 46; i++) { const a = i / 46 * Math.PI * 2 + rnd() * .1, r = SIZE + 3 + rnd() * 14; tree(Math.sin(a) * r, Math.cos(a) * r, 1.4 + rnd() * 1.4); }
  for (const z of [-6, 0, 10, 16]) for (const x of [-2.5, 2.5]) { box(.42, .3, .42, cream, x, 0, z); prop(x, z, .45, () => { add(new THREE.CylinderGeometry(.06, .08, 1.1, 6), teak, x, .85, z); add(new THREE.BoxGeometry(.34, .38, .34), new THREE.MeshBasicMaterial({ color: 0xffdf9a }), x, 1.55, z); add(new THREE.ConeGeometry(.38, .34, 4).rotateY(Math.PI / 4), red, x, 1.9, z); }); circles.push({ x, z, r: .22 }); }
  for (let i = 0; i < 9; i++) { const a = i / 9 * Math.PI * 2, r = 92; add(new THREE.ConeGeometry(20 + rnd() * 14, 16 + rnd() * 18, 6), mat(0x8fae9b), Math.sin(a) * r, 4, Math.cos(a) * r, false); }

  const floorAt = (x, z, y, r) => { let h = 0; for (const b of boxes) if (b.y1 <= y + .36 && b.y1 > h && x > b.x0 - r && x < b.x1 + r && z > b.z0 - r && z < b.z1 + r) h = b.y1; return h; };
  const collide = (p, r, height) => {
    for (const b of boxes) {
      if (b.y1 <= p.y + .36 || b.y0 >= p.y + height) continue;
      const cx = Math.max(b.x0, Math.min(p.x, b.x1)), cz = Math.max(b.z0, Math.min(p.z, b.z1)); let dx = p.x - cx, dz = p.z - cz; const d = Math.hypot(dx, dz);
      if (d >= r) continue;
      if (d > 1e-5) { p.x = cx + dx / d * r; p.z = cz + dz / d * r; }
      else { const e = [[p.x - b.x0, -1, 0], [b.x1 - p.x, 1, 0], [p.z - b.z0, 0, -1], [b.z1 - p.z, 0, 1]].sort((a, c) => a[0] - c[0])[0]; p.x += e[1] * (e[0] + r); p.z += e[2] * (e[0] + r); }
    }
    for (const c of circles) { const dx = p.x - c.x, dz = p.z - c.z, d = Math.hypot(dx, dz), m = c.r + r; if (d < m && d > 1e-5) { p.x = c.x + dx / d * m; p.z = c.z + dz / d * m; } }
    const R = Math.hypot(p.x, p.z); if (R > SIZE) { p.x *= SIZE / R; p.z *= SIZE / R; }
  };
  // props standing between the camera and the player turn see-through (their shadows stay)
  const ghost = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .14, depthWrite: false });
  const clearView = (cam, p) => {
    const dx = p.x - cam.x, dz = p.z - cam.z, L = dx * dx + dz * dz || 1;
    for (const o of occluders) {
      const t = ((o.x - cam.x) * dx + (o.z - cam.z) * dz) / L, k = Math.max(0, Math.min(1, t)), d = Math.hypot(cam.x + dx * k - o.x, cam.z + dz * k - o.z);
      const g = t < .93 && d < o.r; if (g !== o.ghost) { o.ghost = g; for (const [m, own] of o.meshes) m.material = g ? ghost : own; }
    }
  };
  return { clearView, floorAt, collide, solids, ground };
}
