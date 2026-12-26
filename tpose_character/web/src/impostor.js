import * as THREE from 'three';

// One camera-facing quad that shows the right atlas cell for the view angle and frame.
// Sheet layout: columns = frames, rows = directions (0 = front, then turning so 90° faces image-right).
const vert = `
#include <fog_pars_vertex>
varying vec2 vUv;
void main(){
  vUv = uv;
  vec4 mvPosition = modelViewMatrix * vec4(position,1.);
  gl_Position = projectionMatrix * mvPosition;
  vec4 q = projectionMatrix * vec4(mvPosition.xy, mvPosition.z + .35, 1.); // pull depth forward so the feet are not cut by the ground
  gl_Position.z = q.z / q.w * gl_Position.w;
  #include <fog_vertex>
}`;
const frag = `
#include <fog_pars_fragment>
uniform sampler2D map; uniform vec2 grid; uniform vec2 cellA; uniform vec2 cellB; uniform float mixAB; uniform float inset;
varying vec2 vUv;
vec4 cell(vec2 c){ vec2 u = clamp(vUv, inset, 1.-inset); return texture2D(map, vec2((c.x+u.x)/grid.x, 1.-(c.y+1.-u.y)/grid.y)); }
void main(){
  vec4 a = cell(cellA), b = cell(cellB); a.rgb *= a.a; b.rgb *= b.a;
  vec4 c = mix(a, b, mixAB);
  if (c.a < .08) discard;
  gl_FragColor = vec4(c.rgb / c.a, c.a);
  #include <colorspace_fragment>
  #include <fog_fragment>
}`;

export class Impostor extends THREE.Group {
  constructor(character, height) {
    super();
    this.ch = character;
    const size = height / character.scale;              // world size of one cell
    const geo = new THREE.PlaneGeometry(size, size).translate(0, size * (character.ground - 0.5), 0);
    this.mat = new THREE.ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, fog: true, side: THREE.DoubleSide,
      uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, {
        map: { value: null }, grid: { value: new THREE.Vector2(1, 1) }, cellA: { value: new THREE.Vector2() },
        cellB: { value: new THREE.Vector2() }, mixAB: { value: 0 }, inset: { value: 1 / character.cell } }]),
    });
    this.quad = new THREE.Mesh(geo, this.mat); this.quad.renderOrder = 2; this.add(this.quad);
    this.frameLine = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0xffe08a }));
    this.wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ color: 0x00e5ff })); this.wire.visible = false;   // polygon view: the sprite is 2 triangles
    this.quad.add(this.frameLine, this.wire);
    // invisible quad that faces the sun, so the shadow has the pose as seen from the sun
    this.casters = {};
    for (const [n, a] of Object.entries(character.anims)) {
      const t = a.texture.clone(); t.repeat.set(1 / a.frames, 1 / character.dirs);
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: t, alphaTest: .5, colorWrite: false, depthWrite: false, side: THREE.DoubleSide }));
      m.castShadow = true; m.visible = false; this.casters[n] = m; this.add(m);
    }
    this.direction = 0;
  }
  static row(rel, dirs, use) {                           // -> [row, next row, fraction]
    const s = dirs / use, v = ((rel / (2 * Math.PI)) % 1 + 1) % 1 * use, f = Math.floor(v);
    return [f % use * s, (f + 1) % use * s, v - f];
  }
  show(anim, frame, heading, camera, sun, use, blend) {
    const a = this.ch.anims[anim], u = this.mat.uniforms, D = this.ch.dirs; use = Math.min(use, D);
    const p = this.position, cam = Math.atan2(camera.position.x - p.x, camera.position.z - p.z);
    const f = Math.max(0, Math.min(a.frames - 1, Math.floor(frame)));
    let [r0, r1, k] = Impostor.row(heading - cam, D, use);
    if (!blend) { if (k >= .5) r0 = r1; k = 0; }
    u.map.value = a.texture; u.grid.value.set(a.frames, D); u.cellA.value.set(f, r0); u.cellB.value.set(f, r1); u.mixAB.value = k;
    this.direction = r0;
    this.quad.quaternion.copy(camera.quaternion);
    const sa = Math.atan2(sun.x, sun.z); let [s0, s1, sk] = Impostor.row(heading - sa, D, D); if (sk >= .5) s0 = s1;
    for (const [n, m] of Object.entries(this.casters)) {
      m.visible = n === anim; if (!m.visible) continue;
      m.rotation.y = sa; m.material.map.offset.set(f / a.frames, 1 - (s0 + 1) / D);
    }
  }
}

export async function loadCharacter(def) {
  const L = new THREE.TextureLoader(), ch = { ...def, anims: {} };
  await Promise.all(Object.entries(def.anims).map(async ([n, a]) => {
    const t = await L.loadAsync(a.image); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
    ch.anims[n] = { ...a, texture: t };
  }));
  return ch;
}
