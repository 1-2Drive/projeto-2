import * as THREE from 'three';

import { Cabin } from './cockpit';
import { loadPersonGeometry } from './look/pedestrian-walk';
import {
  EGO_LENGTH,
  NPC_LENGTH,
  WheelRig,
  findWheelRig,
  loadCarModel,
  makeCar,
  rigSplitWheels,
  rigUrus,
} from './look/vehicle-rig';

/** glTF models of the vehicles and pedestrians (paths relative to the app's base URL). */
export const MODEL_URLS = {
  ego: 'models/2019_lamborghini_urus.glb',
  vehicle: 'models/renault_clio_moschino.glb',
  pedestrian: 'models/man_in_suit.glb',
};
/** Approximate file sizes, to weight the loading progress. */
const MODEL_WEIGHTS = { ego: 17.3, vehicle: 8.3, pedestrian: 0.2 };

export interface VehicleObject {
  object: THREE.Object3D;
  rig: WheelRig | null;
  wheelbase: number;
  lowPoly: boolean;
}

/**
 * Loads the glTF models once and hands out vehicles: the rigged Urus for the ego, clones of the
 * rigged Clio (sharing geometry, materials and textures) for the other vehicles, and the merged
 * pedestrian geometry. Until a model has loaded, or if it fails, vehicles are the low-poly car.
 */
export class VehicleFactory {
  private ego: { group: THREE.Group; rig: WheelRig } | null = null;
  private clio: { template: THREE.Group; rig: WheelRig; length: number; width: number; height: number } | null = null;
  personGeometry: THREE.BufferGeometry | null = null;
  /** The Urus's size and driver side once it has loaded, for the driver-seat camera. */
  egoCabin: Cabin | null = null;
  /** Called whenever a model arrives, so that layers can swap their placeholders. */
  onChange: () => void = () => undefined;

  /** Loads the three models; `onProgress` gets the overall fraction, `onError` each failure. */
  async load(onProgress: (fraction: number) => void, onError: (what: string) => void): Promise<void> {
    const fraction = { ego: 0, vehicle: 0, pedestrian: 0 };
    const total = MODEL_WEIGHTS.ego + MODEL_WEIGHTS.vehicle + MODEL_WEIGHTS.pedestrian;
    const report = (key: keyof typeof fraction) => (p: number | null) => {
      fraction[key] = p ?? 0.3;
      onProgress((fraction.ego * MODEL_WEIGHTS.ego + fraction.vehicle * MODEL_WEIGHTS.vehicle + fraction.pedestrian * MODEL_WEIGHTS.pedestrian) / total);
    };
    await Promise.all([
      loadCarModel(MODEL_URLS.ego, EGO_LENGTH, report('ego'))
        .then((n) => {
          const group = new THREE.Group();
          group.add(n.group);
          this.ego = { group, rig: rigUrus(group) };
          this.egoCabin = { length: n.dims.L, width: n.dims.W, height: n.dims.H, side: n.side };
          this.onChange();
        })
        .catch((err) => {
          console.error(err);
          onError('Urus');
        }),
      loadCarModel(MODEL_URLS.vehicle, NPC_LENGTH, report('vehicle'), /^FARI_ANTERIORI/) // front headlight units
        .then((n) => {
          const template = new THREE.Group();
          template.add(n.group);
          const rig = rigSplitWheels(template, { spin: /^(RUOTE|CERCHIONE|BULLONI|DISCHI_FRENO)/, steer: /^PINZE_FRENI/, tyre: /^RUOTE/ });
          template.traverse((o) => {
            const mesh = o as THREE.Mesh;
            if (!mesh.isMesh) return;
            mesh.castShadow = !(mesh.material as THREE.Material).transparent; // tinted glass would cast a solid shadow
            mesh.receiveShadow = false;
          });
          this.clio = { template, rig, length: n.dims.L, width: n.dims.W, height: n.dims.H };
          this.onChange();
        })
        .catch((err) => {
          console.error(err);
          onError('Clio');
        }),
      loadPersonGeometry(MODEL_URLS.pedestrian, report('pedestrian'))
        .then((geo) => {
          this.personGeometry = geo;
          this.onChange();
        })
        .catch((err) => {
          console.error(err);
          onError('pedestrian');
        }),
    ]);
  }

  /** The ego vehicle. There is one Urus: it moves from scenario to scenario. */
  makeEgo(length: number, width: number): VehicleObject {
    if (this.ego) return { object: this.ego.group, rig: this.ego.rig, wheelbase: this.ego.rig.wheelbase, lowPoly: false };
    const car = makeCar(length, width, 3);
    return { object: car, rig: null, wheelbase: car.userData['wheelbase'], lowPoly: true };
  }

  /**
   * A translucent copy of the ego for the planned trajectory: the Urus (sharing its geometry) or the
   * low-poly car, every mesh drawn with `material` and casting no shadow.
   */
  makeGhost(material: THREE.Material): THREE.Object3D {
    const ghost = this.ego ? this.ego.group.clone() : makeCar(EGO_LENGTH, 2.0, 0);
    ghost.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.material = material;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
    });
    return ghost;
  }

  /** Another vehicle, scaled to the track's box (length, width, height in metres). */
  makeVehicle(length: number, width: number, height: number, colorIdx: number): VehicleObject {
    if (!this.clio) {
      const car = makeCar(length, width, colorIdx);
      return { object: car, rig: null, wheelbase: car.userData['wheelbase'], lowPoly: true };
    }
    const c = this.clio;
    const clone = c.template.clone();
    const sx = length / c.length;
    clone.scale.set(sx, height / c.height, width / c.width);
    return { object: clone, rig: findWheelRig(clone, c.rig), wheelbase: c.rig.wheelbase * sx, lowPoly: false };
  }
}
