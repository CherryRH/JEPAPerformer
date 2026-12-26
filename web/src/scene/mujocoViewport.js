/**
 * Generic MuJoCo-to-Three.js 3D Viewport.
 *
 * Automatically constructs meshes from any BaseInstrumentEnv scene descriptor
 * and animates bodies directly from MuJoCo world positions & quaternions.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export class MujocoViewport {
  constructor(mountEl, { onKeyClick } = {}) {
    this.mountEl = mountEl;
    this.onKeyClick = onKeyClick || null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#0e131d");
    this.scene.fog = new THREE.Fog("#0e131d", 1.1, 2.8);

    const w = mountEl.clientWidth || 800;
    const h = mountEl.clientHeight || 480;
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.01, 10.0);
    this.camera.position.set(0.01, 0.25, 0.34);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    mountEl.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.14;
    this.controls.maxDistance = 1.4;
    this.controls.target.set(0.01, 0.03, 0.02);

    // MuJoCo uses Z-up; rotating sceneRoot by -90° around X maps (X, Y, Z)_mj -> (X, Z, -Y)_three
    this.sceneRoot = new THREE.Group();
    this.sceneRoot.rotation.x = -Math.PI / 2;
    this.scene.add(this.sceneRoot);

    this.bodyGroups = new Map(); // bodyId -> THREE.Group
    this.keyMeshes = new Map(); // keyIndex -> { mesh, baseColor, isBlack }
    this.activeKeyIndices = [0, 2, 4, 5, 7];
    this.cameraPresets = {};
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    this._setupLightingAndStage();
    this._bindEvents();
    this._animate();
  }

  _setupLightingAndStage() {
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.85);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.55);
    keyLight.position.set(0.28, 0.62, 0.42);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.05;
    keyLight.shadow.camera.far = 2.0;
    const d = 0.35;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-0.35, 0.32, -0.35);
    this.scene.add(rimLight);

    // Subtle dark studio table plane beneath the instrument (Three.js Y-up)
    const floorGeo = new THREE.PlaneGeometry(3.2, 3.2);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x0f1520,
      roughness: 0.78,
      metalness: 0.12,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.0285;
    floor.receiveShadow = true;
    this.scene.add(floor);

    const grid = new THREE.GridHelper(1.2, 24, 0x1e293b, 0x141b29);
    grid.position.y = -0.028;
    this.scene.add(grid);
  }

  loadScene(descriptor, spec) {
    // Clear existing MuJoCo bodies
    while (this.sceneRoot.children.length > 0) {
      this.sceneRoot.remove(this.sceneRoot.children[0]);
    }
    this.bodyGroups.clear();
    this.keyMeshes.clear();

    if (spec && spec.active_channels) {
      this.activeKeyIndices = spec.active_channels.map((c) => c.index);
    }

    for (const body of descriptor.bodies || []) {
      const group = new THREE.Group();
      group.name = body.name;

      for (const geom of body.geoms) {
        const mesh = this._createGeomMesh(geom, body);
        if (!mesh) continue;
        group.add(mesh);

        if (body.key_index !== null && body.key_index !== undefined) {
          this.keyMeshes.set(body.key_index, {
            mesh,
            baseColor: mesh.material.color.clone(),
            isBlack: body.name.includes("#"),
          });
        }
      }

      this.sceneRoot.add(group);
      this.bodyGroups.set(String(body.id), group);
    }

    this.cameraPresets = descriptor.camera_presets || {};
    this.setCameraPreset("pianist");
  }

  _createGeomMesh(geom, body) {
    let geometry = null;
    const [sx, sy, sz] = geom.size;

    if (geom.type === "box") {
      geometry = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
    } else if (geom.type === "sphere") {
      geometry = new THREE.SphereGeometry(sx, 20, 16);
    } else if (geom.type === "capsule") {
      geometry = new THREE.CapsuleGeometry(sx, sy * 2, 10, 18);
      geometry.rotateX(Math.PI / 2); // Align Three.js Y-axis capsule with MuJoCo Z-axis
    } else if (geom.type === "cylinder") {
      geometry = new THREE.CylinderGeometry(sx, sx, sy * 2, 20);
      geometry.rotateX(Math.PI / 2);
    }
    if (!geometry) return null;

    const [r, g, b, a] = geom.rgba;
    const color = new THREE.Color(r, g, b);

    // Subtle material tuning by part role for studio realism
    let roughness = 0.42;
    let metalness = 0.12;
    if (geom.name.startsWith("g_key_")) {
      const isBlack = body.name.includes("#");
      roughness = isBlack ? 0.32 : 0.18;
      metalness = 0.04;
    } else if (geom.name.includes("brass")) {
      roughness = 0.24;
      metalness = 0.85;
    } else if (geom.name.includes("felt")) {
      roughness = 0.95;
      metalness = 0.0;
    } else if (geom.name.includes("tip")) {
      roughness = 0.35;
      metalness = 0.1;
    } else if (geom.name.includes("prox") || geom.name.includes("dist")) {
      roughness = 0.28;
      metalness = 0.32;
    } else if (geom.name.includes("keybed") || geom.name.includes("nameboard") || geom.name.includes("cheek") || geom.name.includes("keyslip")) {
      roughness = 0.36;
      metalness = 0.08;
    }

    const material = new THREE.MeshStandardMaterial({
      color,
      roughness,
      metalness,
      transparent: a < 0.99,
      opacity: a,
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(geom.pos[0], geom.pos[1], geom.pos[2]);
    // MuJoCo quaternion is [w, x, y, z] -> Three.js is (x, y, z, w)
    mesh.quaternion.set(geom.quat[1], geom.quat[2], geom.quat[3], geom.quat[0]);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.keyIndex = body.key_index;
    return mesh;
  }

  setCameraPreset(name) {
    const preset = this.cameraPresets[name];
    if (!preset) return;
    // Convert MuJoCo (x, y, z) to Three.js (x, z, -y)
    const [px, py, pz] = preset.pos;
    const [tx, ty, tz] = preset.target;
    this.camera.position.set(px, pz, -py);
    this.controls.target.set(tx, tz, -ty);
    this.controls.update();
  }

  updateFrame(frame) {
    if (!frame || !frame.transforms) return;

    for (const [bid, tf] of Object.entries(frame.transforms)) {
      const group = this.bodyGroups.get(bid);
      if (!group) continue;
      group.position.set(tf[0], tf[1], tf[2]);
      group.quaternion.set(tf[4], tf[5], tf[6], tf[3]);
    }

    // Visual key illumination: cyan when physically pressed, subtle amber hint when targeted
    const depths = frame.key_depths || [];
    const targets = frame.target_active || [];
    const targetKeySet = new Set();
    targets.forEach((isTarg, activeIdx) => {
      if (isTarg && activeIdx < this.activeKeyIndices.length) {
        targetKeySet.add(this.activeKeyIndices[activeIdx]);
      }
    });

    for (const [keyIdx, info] of this.keyMeshes.entries()) {
      const d = depths[keyIdx] || 0;
      const isTarget = targetKeySet.has(keyIdx);
      if (d > 0.45) {
        info.mesh.material.emissive.setHex(0x0ea5e9);
        info.mesh.material.emissiveIntensity = Math.min(0.65, d * 0.65);
      } else if (isTarget) {
        info.mesh.material.emissive.setHex(0xf59e0b);
        info.mesh.material.emissiveIntensity = 0.22;
      } else {
        info.mesh.material.emissive.setHex(0x000000);
        info.mesh.material.emissiveIntensity = 0.0;
      }
    }
  }

  _bindEvents() {
    this._onResize = () => {
      const w = this.mountEl.clientWidth || 800;
      const h = this.mountEl.clientHeight || 480;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    };
    window.addEventListener("resize", this._onResize);

    // Click on an active 3D piano key to trigger physical strike in manual mode
    this.renderer.domElement.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0 || !this.onKeyClick) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);

      const meshes = Array.from(this.keyMeshes.values()).map((v) => v.mesh);
      const hits = this.raycaster.intersectObjects(meshes, false);
      if (hits.length > 0) {
        const keyIdx = hits[0].object.userData.keyIndex;
        const activeIdx = this.activeKeyIndices.indexOf(keyIdx);
        if (activeIdx !== -1) {
          this.onKeyClick(activeIdx, true);
        }
      }
    });

    window.addEventListener("pointerup", () => {
      if (this.onKeyClick) this.onKeyClick(-1, false);
    });
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
