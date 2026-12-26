import * as THREE from 'three';
import { Impostor, loadCharacter } from './impostor.js';
import { loadModel } from './model.js';
import { buildWorld } from './world.js';

const cfg = { display: '3d', directions: 16, blend: false, showCollider: false, polygon: 'off', height: 1.7, walkSpeed: 1.9, runSpeed: 4.6, jumpSpeed: 5.6, gravity: 15, ...window.GAME_CONFIG };
const $ = id => document.getElementById(id);
const TH = /^th/i.test(cfg.language || navigator.language), say = (en, th) => TH ? th : en;
if (TH) { document.documentElement.lang = 'th'; for (const e of document.querySelectorAll('[data-th]')) e.textContent = e.dataset.th; }

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xbfdde6); scene.fog = new THREE.Fog(0xbfdde6, 34, 110);
const camera = new THREE.PerspectiveCamera(42, 1, .1, 220);
scene.add(new THREE.HemisphereLight(0xe8f4ff, 0x8a8a5a, 1.7));
const sunDir = new THREE.Vector3(-.55, .8, .62).normalize(), sun = new THREE.DirectionalLight(0xfff0d2, 2.6);
sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -16, right: 16, top: 16, bottom: -16, near: 1, far: 70 }); sun.shadow.bias = -.0006; sun.shadow.normalBias = .03;
scene.add(sun, sun.target);
const world = buildWorld(scene);

// ---------- input
const keys = new Set(), stick = { x: 0, y: 0, id: null }, touch = { run: false };
let jumpAsk = 0, yaw = 0, pitch = .2, dist = 6.2;
const typing = e => /INPUT|TEXTAREA|SELECT/.test(e.target.tagName);
addEventListener('keydown', e => {
  if (typing(e)) return; if (/^(Arrow|Space)/.test(e.code)) e.preventDefault(); if (e.repeat) return; keys.add(e.code);
  if (e.code === 'Space') jumpAsk = .12; if (e.code === 'KeyC') toggleSit(); if (e.code === 'Digit1') setDirs(8); if (e.code === 'Digit2') setDirs(16); if (e.code === 'KeyB') setBlend(!cfg.blend); if (e.code === 'KeyT') setDisplay(MODES[(MODES.indexOf(cfg.display) + 1) % 3]); if (e.code === 'KeyV') setDebug(!cfg.showCollider); if (e.code === 'KeyP') setPolygon(POLY[(POLY.indexOf(cfg.polygon) + 1) % 3]);
});
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
const drags = new Map(), view = $('view'); let pinch = 0;
view.addEventListener('pointerdown', e => { drags.set(e.pointerId, [e.clientX, e.clientY]); view.setPointerCapture(e.pointerId); });
view.addEventListener('pointermove', e => {
  const d = drags.get(e.pointerId); if (!d) return; const dx = e.clientX - d[0], dy = e.clientY - d[1]; d[0] = e.clientX; d[1] = e.clientY;
  if (drags.size === 2) { const [a, b] = [...drags.values()], n = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) dist *= pinch / n; pinch = n; } else { yaw -= dx * .0065; pitch += dy * .005; }
});
for (const t of ['pointerup', 'pointercancel']) view.addEventListener(t, e => { drags.delete(e.pointerId); pinch = 0; });
view.addEventListener('wheel', e => { e.preventDefault(); dist *= Math.exp(e.deltaY * .001); }, { passive: false });
const pad = $('stick'), nub = $('nub');
const moveStick = e => { const r = pad.getBoundingClientRect(); let x = (e.clientX - r.left) / r.width * 2 - 1, y = (e.clientY - r.top) / r.height * 2 - 1; const n = Math.max(1, Math.hypot(x, y)); stick.x = x / n; stick.y = y / n; nub.style.transform = `translate(${stick.x * 34}px,${stick.y * 34}px)`; };
pad.addEventListener('pointerdown', e => { stick.id = e.pointerId; pad.setPointerCapture(e.pointerId); moveStick(e); });
pad.addEventListener('pointermove', e => { if (e.pointerId === stick.id) moveStick(e); });
for (const t of ['pointerup', 'pointercancel']) pad.addEventListener(t, () => { stick.x = stick.y = 0; stick.id = null; nub.style.transform = ''; });
$('bJump').addEventListener('pointerdown', () => { jumpAsk = .12; }); $('bSit').addEventListener('click', () => toggleSit());
$('bRun').addEventListener('click', () => { touch.run = !touch.run; $('bRun').setAttribute('aria-pressed', touch.run); });

// ---------- options
const MODES = ['sprite', '3d', 'both'];
function setDisplay(m) { cfg.display = m; for (const x of MODES) $('m_' + x).setAttribute('aria-pressed', x === m); $('spriteOpts').hidden = m === '3d'; }
for (const x of MODES) $('m_' + x).onclick = () => setDisplay(x);
function setDirs(n) { cfg.directions = n; $('d8').setAttribute('aria-pressed', n === 8); $('d16').setAttribute('aria-pressed', n === 16); }
function setBlend(v) { cfg.blend = v; $('oBlend').checked = v; }
function setDebug(v) { cfg.showCollider = v; $('oCol').checked = v; }
const POLY = ['off', 'lines', 'clay'];
function setPolygon(v) {
  cfg.polygon = v; for (const x of POLY) $('p_' + x).setAttribute('aria-pressed', x === v);
  model.polygon(v); player.wire.visible = v !== 'off'; $('polyInfo').hidden = v === 'off';
  $('polyInfo').textContent = `3D ${model.triangles.toLocaleString('en-US')} ${say('triangles', 'สามเหลี่ยม')} · Sprite 2`;
}
for (const x of POLY) $('p_' + x).onclick = () => setPolygon(x);
$('d8').onclick = () => setDirs(8); $('d16').onclick = () => setDirs(16); $('oBlend').onchange = e => setBlend(e.target.checked); $('oCol').onchange = e => setDebug(e.target.checked);
for (const b of document.querySelectorAll('button,input')) b.addEventListener('click', () => b.blur());

// ---------- player: an invisible capsule that moves, plus one picture quad
const RADIUS = .3, P = { pos: new THREE.Vector3(0, 0, 9), vy: 0, speed: 0, heading: Math.PI, grounded: true, sit: 0, sitting: false, cycle: 0, idle: 0, land: 0, air: 0 };
function toggleSit() { if (P.grounded) P.sitting = !P.sitting; }
let player, model, capsule, blob, blob2; const side = new THREE.Vector3();

function step(dt) {
  let ix = (keys.has('KeyD') || keys.has('ArrowRight')) - (keys.has('KeyA') || keys.has('ArrowLeft')) + stick.x, iz = (keys.has('KeyS') || keys.has('ArrowDown')) - (keys.has('KeyW') || keys.has('ArrowUp')) + stick.y;
  let m = Math.min(1, Math.hypot(ix, iz)); if (m < .12) m = 0;
  jumpAsk -= dt; if (P.sitting && (m || jumpAsk > 0)) P.sitting = false;
  P.sit = Math.max(0, Math.min(1, P.sit + (P.sitting ? dt : -dt) * 3)); const free = P.sit < .05;
  const run = keys.has('ShiftLeft') || keys.has('ShiftRight') || touch.run, want = free ? m * (run ? cfg.runSpeed : cfg.walkSpeed) : 0;
  P.speed += (want - P.speed) * (1 - Math.exp(-dt * (P.grounded ? 12 : 3)));
  if (m && free) { const a = Math.atan2(ix, iz) + yaw; let d = (a - P.heading) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; P.heading += d * (1 - Math.exp(-dt * 12)); }
  const bx = P.pos.x, bz = P.pos.z; P.pos.x += Math.sin(P.heading) * P.speed * dt; P.pos.z += Math.cos(P.heading) * P.speed * dt; world.collide(P.pos, RADIUS, cfg.height);
  const moved = Math.hypot(P.pos.x - bx, P.pos.z - bz);
  const floor = world.floorAt(P.pos.x, P.pos.z, P.pos.y, RADIUS * .6);
  if (P.grounded && jumpAsk > 0 && free) { P.vy = cfg.jumpSpeed; P.grounded = false; P.air = 0; jumpAsk = 0; }
  if (P.grounded) { if (floor < P.pos.y - .4) { P.grounded = false; P.vy = 0; P.air = .2; } else P.pos.y += (floor - P.pos.y) * Math.min(1, dt * 18); }
  else { P.air += dt; P.vy -= cfg.gravity * dt; P.pos.y += P.vy * dt; if (P.vy <= 0 && P.pos.y <= floor) { P.pos.y = floor; P.vy = 0; P.grounded = true; P.land = .13; } }
  P.land -= dt; P.idle += dt; P.moved = moved / dt;
  const A = player.ch.anims, gait = P.moved > (cfg.walkSpeed + cfg.runSpeed) / 2 ? 'run' : 'walk';
  if (P.moved > .15) P.cycle = (P.cycle + moved / (A[gait].stride * cfg.height)) % 1; else P.cycle = 0;
  if (!P.grounded) { P.anim = 'jump'; P.frame = P.air < .05 ? 0 : P.vy > .8 ? 1 : 2; }
  else if (P.sit > .02) { P.anim = 'sit'; P.frame = P.sit * (A.sit.frames - .01); }
  else if (P.moved > .15) { P.anim = gait; P.frame = P.cycle * A[gait].frames; }
  else if (P.land > 0) { P.anim = 'jump'; P.frame = 3; }
  else { P.anim = 'idle'; P.frame = P.idle * A.idle.fps % A.idle.frames; }
}

const ray = new THREE.Raycaster(), target = new THREE.Vector3(), dirV = new THREE.Vector3(); let camDist = dist;
function moveCamera(dt) {
  pitch = Math.max(-.02, Math.min(.85, pitch)); dist = Math.max(cfg.polygon === 'off' ? 2.6 : 1.3, Math.min(14, dist));
  target.lerp(dirV.set(P.pos.x, P.pos.y + cfg.height * .62, P.pos.z), 1 - Math.exp(-dt * 14));
  dirV.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
  ray.set(target, dirV); ray.far = dist; const h = ray.intersectObjects(world.solids, false)[0], want = h ? Math.max(1.4, h.distance - .25) : dist;
  camDist = want < camDist ? want : camDist + (want - camDist) * (1 - Math.exp(-dt * 5));
  camera.position.copy(target).addScaledVector(dirV, camDist); camera.position.y = Math.max(.25, camera.position.y); camera.lookAt(target); world.clearView(camera.position, P.pos);
}

const names = say({ idle: 'stand', walk: 'walk', run: 'run', jump: 'jump', sit: 'sit' }, { idle: 'ยืน', walk: 'เดิน', run: 'วิ่ง', jump: 'กระโดด', sit: 'นั่ง' }); let fpsT = 0, fpsN = 0, size = '';
function frame(dt) {
  const w = innerWidth, h = innerHeight, s = `${w}x${h}`; if (s !== size) { size = s; renderer.setSize(w, h, false); camera.aspect = w / h; camera.fov = w < h ? 54 : 42; camera.updateProjectionMatrix(); }
  for (let t = dt; t > 1e-4; t -= 1 / 60) step(Math.min(t, 1 / 60)); moveCamera(dt);
  const both = cfg.display === 'both'; side.set(Math.cos(yaw), 0, -Math.sin(yaw)).multiplyScalar(both ? .62 : 0);   // side by side, always across the screen
  player.visible = cfg.display !== '3d'; model.visible = cfg.display !== 'sprite';
  model.position.copy(P.pos).add(side); if (model.visible) model.show(P, dt);
  player.position.copy(P.pos).sub(side); if (player.visible) player.show(P.anim, P.frame, P.heading, camera, sunDir, cfg.directions, cfg.blend);
  const fl = world.floorAt(P.pos.x, P.pos.z, P.pos.y, 0), hgt = P.pos.y - fl; blob.position.set(P.pos.x - side.x, fl + .03, P.pos.z - side.z); blob2.visible = both; blob2.position.set(P.pos.x + side.x, fl + .03, P.pos.z + side.z); blob.material.opacity = .42 * Math.max(0, 1 - hgt / 2.5);
  capsule.position.set(P.pos.x, P.pos.y + cfg.height / 2, P.pos.z); capsule.visible = player.frameLine.visible = cfg.showCollider;
  sun.target.position.copy(P.pos); sun.position.copy(P.pos).addScaledVector(sunDir, 32);
  renderer.render(scene, camera);
  fpsT += dt; fpsN++; if (fpsT > .4) { $('stat').textContent = `${names[P.anim]}${player.visible ? ` · ${say('direction', 'ทิศ')} ${Math.round(player.direction * cfg.directions / player.ch.dirs) + 1}/${cfg.directions}` : ''} · ${Math.round(fpsN / fpsT)} FPS`; fpsT = fpsN = 0; }
}

(async () => { try {
  const [ch, m3] = await Promise.all([loadCharacter(window.CHARACTER), loadModel(window.CHARACTER_GLB, cfg.height)]); model = m3; scene.add(model);
  player = new Impostor(ch, cfg.height); scene.add(player);
  capsule = new THREE.Mesh(new THREE.CapsuleGeometry(RADIUS, cfg.height - RADIUS * 2, 4, 12), new THREE.MeshBasicMaterial({ color: 0x1769ff, wireframe: true })); scene.add(capsule);
  const bt = document.createElement('canvas'); bt.width = bt.height = 64; const g = bt.getContext('2d'), gr = g.createRadialGradient(32, 32, 2, 32, 32, 31); gr.addColorStop(0, '#000'); gr.addColorStop(1, 'transparent'); g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  blob = new THREE.Mesh(new THREE.PlaneGeometry(1.05, .95).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(bt), transparent: true, depthWrite: false })); blob.renderOrder = 1; blob2 = blob.clone(); scene.add(blob, blob2);
  setDisplay(MODES.includes(cfg.display) ? cfg.display : '3d');
  setDirs(cfg.directions === 8 ? 8 : 16); setBlend(cfg.blend); setDebug(cfg.showCollider); setPolygon(POLY.includes(cfg.polygon) ? cfg.polygon : 'off'); target.copy(P.pos).y += 1; $('load').remove();
  let last = performance.now(); renderer.setAnimationLoop(t => { const dt = Math.min(.1, Math.max(.001, (t - last) / 1000)); last = t; frame(dt); });
  window.GAME = { model, setDisplay, setPolygon, P, cfg, camera, renderer, player, look: (y, p, d) => { yaw = y; pitch = p; if (d) dist = camDist = d; }, keys };
} catch (e) { $('load').textContent = say('Could not load the character: ', 'โหลดตัวละครไม่สำเร็จ: ') + (e.message || say('character.js is unreadable', 'อ่านไฟล์ character.js ไม่ได้')); console.error(e); } })();
