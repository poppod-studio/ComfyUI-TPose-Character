import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// The same character as a real skinned mesh. Poses follow the game state, like the sprite does.
export class Model3D extends THREE.Group {
  constructor(gltf, height) {
    super();
    this.root = gltf.scene; this.root.scale.setScalar(height); this.add(this.root);
    const skins = []; this.root.traverse(o => { if (o.isSkinnedMesh) skins.push(o); });
    this.skins = skins; this.triangles = 0;
    for (const o of skins) {
      const map = o.material.map, flat = o.material.name === 'low poly'; map.anisotropy = 8;
      // the texture already contains soft light, so only part of it reacts to the scene lights. Flat colours have none: there the light shows the facets
      o.material = new THREE.MeshLambertMaterial({ map, emissiveMap: map, emissive: 0xffffff, emissiveIntensity: flat ? .12 : .5, color: new THREE.Color().setScalar(flat ? .8 : .52) });
      o.castShadow = o.receiveShadow = true; o.frustumCulled = false; this.triangles += o.geometry.index.count / 3;
      // polygon view: the same mesh drawn again as lines, moved by the same bones
      o.userData.color = o.material; o.userData.clay = new THREE.MeshLambertMaterial({ color: 0xd9d2c5, flatShading: true });
      const w = new THREE.SkinnedMesh(o.geometry, new THREE.MeshBasicMaterial({ wireframe: true, transparent: true, depthWrite: false }));
      w.bind(o.skeleton, o.bindMatrix); w.frustumCulled = false; w.visible = false; o.userData.wire = w; o.parent.add(w);
    }
    this.mixer = new THREE.AnimationMixer(this.root); this.actions = {}; this.jumpT = 0;
    for (const c of gltf.animations) { const a = this.mixer.clipAction(c); a.play(); a.paused = true; a.weight = c.name === 'idle' ? 1 : 0; this.actions[c.name] = a; }
  }
  polygon(mode) {                                        // 'off', 'lines' (over the texture) or 'clay' (no texture)
    for (const o of this.skins) {
      const { color, clay, wire } = o.userData; o.material = mode === 'clay' ? clay : color;
      Object.assign(o.material, { polygonOffset: mode !== 'off', polygonOffsetFactor: 1, polygonOffsetUnits: 1 });   // push the skin back so the lines stay on top
      wire.visible = mode !== 'off'; wire.material.color.set(mode === 'clay' ? 0x2b2016 : 0x00e5ff); wire.material.opacity = mode === 'clay' ? .5 : .22;
    }
  }
  show(P, dt) {                                          // P = player state from main.js
    const k = 1 - Math.exp(-dt * 14); let sum = 0;
    for (const [n, a] of Object.entries(this.actions)) { a.weight += ((n === P.anim ? 1 : 0) - a.weight) * k; if (a.weight < .001) a.weight = 0; sum += a.weight; }
    for (const a of Object.values(this.actions)) a.setEffectiveWeight(a.weight / sum);
    const T = n => this.actions[n].getClip().duration, want = Math.floor(P.frame);
    if (P.anim === 'jump') this.jumpT = want < this.jumpT ? want : this.jumpT + (want - this.jumpT) * (1 - Math.exp(-dt * 12)); else this.jumpT *= 1 - k;
    this.actions.idle.time = (P.idle * .5) % T('idle'); this.actions.walk.time = P.cycle * T('walk'); this.actions.run.time = P.cycle * T('run');
    this.actions.jump.time = this.jumpT / 3 * T('jump'); this.actions.sit.time = Math.min(.999, P.sit) * T('sit');
    this.mixer.update(0); this.rotation.y = P.heading;
  }
}

export async function loadModel(base64, height) {
  const bin = atob(base64), u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Model3D(await new GLTFLoader().parseAsync(u8.buffer, ''), height);
}
