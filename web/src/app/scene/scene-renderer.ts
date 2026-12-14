import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { CameraMode } from '../models/view.model';
import { clearEyeDistance } from './camera-occlusion';
import { CABIN_DEFAULT, CALIBRATION_DEFAULT, Cabin, CockpitCalibration, HEAD_PITCH, Head, eyeInVehicle, headQuaternion, turnHead } from './cockpit';
import { clamp } from './coords';
import { SceneLights, createLights, followWithSun } from './look/lights';
import { applySky } from './look/sky';
import { RoadMaterials, createRoadMaterials } from './look/textures';

export type FrameHook = (dt: number) => void;

/** Chase camera offset and look-at point, in the ego frame (x forward, y up), as in the prototype. */
const CHASE_EYE = new THREE.Vector3(-10.5, 4.2, 0);
const CHASE_LOOK = new THREE.Vector3(6, 1.2, 0);
/** Top camera height (m), north up. */
const TOP_HEIGHT = 120;
/** Where the orbit camera starts, relative to the ego. */
const ORBIT_START = new THREE.Vector3(-22, 16, 22);
/** Among buildings: behind the ego and above it, in the ego frame, looking down the street. */
const ORBIT_START_STREET = new THREE.Vector3(-24, 18, 4);
/** Field of view and near plane of the driver-seat camera (the cabin is a few centimetres away). */
const COCKPIT_FOV = 68;
const COCKPIT_NEAR = 0.02;
/** Warm light inside the cabin, on only in the driver seat (the demo's cabinLight). */
const CABIN_LIGHT_INTENSITY = 1.2;

/**
 * Three.js scene with the look of the prototype: renderer settings, sky, fog, environment map,
 * lights, ground, and the orbit, chase, top and driver-seat cameras that follow `focus` (the ego).
 * Plain TypeScript: the viewer component creates it, feeds it the canvas size and disposes it.
 */
export class SceneRenderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(55, 1, 0.1, 2000);
  readonly controls: OrbitControls;
  readonly lights: SceneLights;
  readonly materials: RoadMaterials;
  readonly ground: THREE.Mesh;
  /** What the cameras and the sun follow: the ego vehicle's group. */
  readonly focus = new THREE.Group();
  /** Boxes (buildings) the orbit camera pulls in front of, so they never hide the ego. */
  occluders: THREE.Box3[] = [];
  /** The ego model's size and driver side (set when the Urus loads), for the driver-seat eye. */
  cabin: Cabin = CABIN_DEFAULT;
  /** Where the driver's eye is (the calibration panel). */
  calibration: CockpitCalibration = CALIBRATION_DEFAULT;
  /** Where the driver looks, turned by dragging in the driver seat. */
  head: Head = { yaw: 0, pitch: HEAD_PITCH };

  private cameraMode: CameraMode | null = null;
  private readonly hooks = new Set<FrameHook>();
  private rafId = 0;
  private last = 0;
  private firstCameraFrame = true;
  private readonly lastFocusPos = new THREE.Vector3();
  private readonly tmp = new THREE.Vector3();
  /** Where the user put the orbit camera; the rendered one may be pulled in front of a building. */
  private readonly orbitEye = new THREE.Vector3();
  private orbitPulled = false;
  private frameMs = 16;
  private adaptClock = 0;
  private width = 1;
  private height = 1;
  /** Rendered / wanted orbit distance: drops at once in front of a wall, recovers over ~1 s. */
  private orbitReach = 1;
  private readonly cabinLight = new THREE.PointLight('#fff1dc', 0, 3.5);
  private drag: { id: number; x: number; y: number } | null = null;
  private readonly canvas: HTMLCanvasElement;
  private readonly tmpQ = new THREE.Quaternion();

  constructor(canvas: HTMLCanvasElement) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.AgXToneMapping; // filmic, without ACES's hue shifts
    renderer.toneMappingExposure = 1.25;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer = renderer;

    applySky(this.scene, renderer);
    this.lights = createLights(this.scene);
    this.materials = createRoadMaterials(renderer);

    this.camera.position.set(-60, 45, 60);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 520;

    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000), this.materials.ground); // edge well past the fog
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    this.scene.add(this.ground, this.focus);

    this.cabinLight.position.set(0.1, 1.45, 0);
    this.focus.add(this.cabinLight);
    this.canvas = canvas;
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerUp);
  }

  // Driver seat: dragging turns the head (the other cameras leave the pointer to OrbitControls).
  private readonly onPointerDown = (ev: PointerEvent): void => {
    if (this.cameraMode !== 'cockpit') return;
    this.drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY };
    this.canvas.setPointerCapture?.(ev.pointerId);
    this.canvas.style.cursor = 'grabbing';
  };

  private readonly onPointerMove = (ev: PointerEvent): void => {
    if (this.cameraMode !== 'cockpit' || !this.drag || ev.pointerId !== this.drag.id) return;
    this.head = turnHead(this.head, ev.clientX - this.drag.x, ev.clientY - this.drag.y);
    this.drag.x = ev.clientX;
    this.drag.y = ev.clientY;
  };

  private readonly onPointerUp = (ev: PointerEvent): void => {
    if (!this.drag || ev.pointerId !== this.drag.id) return;
    this.drag = null;
    this.canvas.style.cursor = this.cameraMode === 'cockpit' ? 'grab' : '';
  };

  /** Canvas size in CSS pixels. */
  /**
   * Keeps the frame rate smooth on slower GPUs: when frames take longer than ~22 ms the pixel ratio
   * drops (down to 1), and it rises again when there is headroom (up to the device's, max 2).
   */
  private adaptResolution(dt: number): void {
    if (dt <= 0) return;
    this.frameMs += (dt * 1000 - this.frameMs) * 0.05;
    if (++this.adaptClock < 45) return;
    this.adaptClock = 0;
    const max = Math.min(window.devicePixelRatio, 2);
    const cur = this.renderer.getPixelRatio();
    let next = cur;
    if (this.frameMs > 22 && cur > 1) next = Math.max(1, cur - 0.25);
    else if (this.frameMs < 13 && cur < max) next = Math.min(max, cur + 0.25);
    if (next !== cur) {
      this.renderer.setPixelRatio(next);
      this.renderer.setSize(this.width, this.height, false);
    }
  }

  setSize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  get currentCamera(): CameraMode | null {
    return this.cameraMode;
  }

  setCamera(mode: CameraMode): void {
    if (mode === this.cameraMode) return;
    this.cameraMode = mode;
    this.controls.enabled = mode === 'orbit';
    this.camera.up.set(0, 1, 0);
    if (mode === 'orbit') {
      this.controls.target.copy(this.focus.position);
      this.focus.updateWorldMatrix(true, false);
      if (this.occluders.length) this.camera.position.copy(this.focus.localToWorld(ORBIT_START_STREET.clone()));
      else this.camera.position.copy(this.focus.position).add(ORBIT_START);
      this.orbitReach = 1;
    }
    const cockpit = mode === 'cockpit';
    if (cockpit) this.head = { yaw: 0, pitch: HEAD_PITCH };
    this.drag = null;
    this.canvas.style.cursor = cockpit ? 'grab' : '';
    this.cabinLight.intensity = cockpit ? CABIN_LIGHT_INTENSITY : 0;
    this.camera.fov = cockpit ? COCKPIT_FOV : 55;
    this.camera.near = cockpit ? COCKPIT_NEAR : 0.1;
    this.camera.updateProjectionMatrix();
    this.firstCameraFrame = true;
  }

  /** Runs `hook(dt)` before every frame is drawn. Returns a function that removes it. */
  addFrameHook(hook: FrameHook): () => void {
    this.hooks.add(hook);
    return () => this.hooks.delete(hook);
  }

  start(): void {
    if (this.rafId) return;
    this.last = performance.now();
    const frame = () => {
      // performance.now(), not the rAF timestamp: those can arrive out of order (background tabs, headless).
      const now = performance.now();
      const dt = clamp((now - this.last) / 1000, 0, 0.1);
      this.last = now;
      this.adaptResolution(dt);
      for (const hook of this.hooks) hook(dt);
      this.updateCamera(dt);
      this.renderer.render(this.scene, this.camera);
      // OrbitControls reads the camera between frames (drags, wheel): give it back the user's eye.
      if (this.orbitPulled) {
        this.camera.position.copy(this.orbitEye);
        this.orbitPulled = false;
      }
      this.rafId = requestAnimationFrame(frame);
    };
    this.rafId = requestAnimationFrame(frame);
  }

  stop(): void {
    cancelAnimationFrame(this.rafId);
    this.rafId = 0;
  }

  private updateCamera(dt: number): void {
    const focusPos = this.focus.position;
    this.focus.updateWorldMatrix(true, false); // localToWorld below needs this frame's pose
    const k = this.firstCameraFrame ? 1 : 1 - Math.exp(-dt * 5);
    this.firstCameraFrame = false;
    if (this.cameraMode === 'orbit') {
      // The orbit camera moves with the ego, keeping the user's angle and distance.
      this.tmp.subVectors(focusPos, this.lastFocusPos);
      this.camera.position.add(this.tmp);
      this.controls.target.add(this.tmp);
      this.controls.update();
      this.pullOrbitIn(dt);
    } else if (this.cameraMode === 'chase') {
      const want = this.focus.localToWorld(CHASE_EYE.clone());
      this.camera.position.lerp(want, k);
      this.camera.lookAt(this.focus.localToWorld(CHASE_LOOK.clone()));
    } else if (this.cameraMode === 'top') {
      this.camera.position.lerp(this.tmp.copy(focusPos).add(new THREE.Vector3(0, TOP_HEIGHT, 0)), k);
      this.camera.up.set(0, 0, -1); // north up
      this.camera.lookAt(focusPos);
    } else if (this.cameraMode === 'cockpit') {
      // Fixed to the car (no easing): the eye moves and turns with it, the head on top.
      this.camera.position.copy(this.focus.localToWorld(eyeInVehicle(this.calibration, this.cabin, this.tmp)));
      this.camera.quaternion.copy(this.focus.getWorldQuaternion(this.tmpQ)).multiply(headQuaternion(this.head));
    }
    this.lastFocusPos.copy(focusPos);
    followWithSun(this.lights.sun, focusPos);
  }

  /**
   * Keeps the buildings out of the way of the orbit camera: with one between the ego and the eye,
   * the camera moves in along the same line to just in front of it (at once), and back out smoothly
   * when the view clears. The user's angle and distance are kept (orbitEye).
   */
  private pullOrbitIn(dt: number): void {
    const target = this.controls.target;
    const full = this.camera.position.distanceTo(target);
    if (full < 1e-6) return;
    const reach = Math.min(1, clearEyeDistance(target, this.camera.position, this.occluders) / full);
    this.orbitReach = reach < this.orbitReach ? reach : this.orbitReach + (reach - this.orbitReach) * (1 - Math.exp(-dt * 3));
    if (this.orbitReach > 0.999) return;
    this.orbitEye.copy(this.camera.position);
    this.orbitPulled = true;
    this.camera.position.sub(target).multiplyScalar(this.orbitReach).add(target);
  }

  dispose(): void {
    this.stop();
    this.hooks.clear();
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointercancel', this.onPointerUp);
    this.controls.dispose();
    const textures = new Set<THREE.Texture>();
    this.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry?.dispose();
      for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        for (const value of Object.values(m)) if (value instanceof THREE.Texture) textures.add(value);
        m.dispose();
      }
    });
    for (const t of textures) t.dispose();
    if (this.scene.background instanceof THREE.Texture) this.scene.background.dispose();
    this.scene.environment?.dispose();
    this.renderer.dispose();
  }
}
