import * as THREE from 'three';

// Outdoor sky, ported from the prototype (public/demo/main.js), drawn once into equirectangular
// canvases. The background is the sky alone: deep blue overhead, paling to a haze at the horizon,
// the same colour as the fog, so distant objects fade into it. The environment map (reflections and
// ambient light) is a paler sky above a grey-brown street with a soft glow around the sun.

type Rgb = [number, number, number];

export const SKY: { zenith: Rgb; horizon: Rgb; ground: Rgb; envZenith: Rgb } = {
  zenith: [86, 132, 190],
  horizon: [206, 216, 224],
  ground: [104, 100, 92],
  envZenith: [138, 162, 196],
};

export const SUN_DIR = new THREE.Vector3(60, 95, 35).normalize();

/** Fog from 220 to 700 m, in the horizon colour. */
export const FOG_NEAR = 220;
export const FOG_FAR = 700;

export function skyTexture({ ground, glow }: { ground: boolean; glow: boolean }): THREE.CanvasTexture {
  const W = 256;
  const H = 128;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(W, H);
  const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * t);
  const d = new THREE.Vector3();
  for (let y = 0; y < H; y++) {
    const elev = (0.5 - (y + 0.5) / H) * Math.PI; // canvas top = zenith
    for (let x = 0; x < W; x++) {
      let col: number[];
      if (elev >= 0) col = mix(SKY.horizon, ground ? SKY.envZenith : SKY.zenith, Math.pow(elev / (Math.PI / 2), 0.55));
      else col = ground ? mix(SKY.horizon, SKY.ground, Math.min(1, -elev / 0.12)) : SKY.horizon;
      if (glow && elev > -0.05) {
        const az = ((x + 0.5) / W - 0.5) * Math.PI * 2; // three.js equirect: u = atan(z, x) / 2pi + 0.5
        d.set(Math.cos(elev) * Math.cos(az), Math.sin(elev), Math.cos(elev) * Math.sin(az));
        const g = Math.pow(Math.max(0, d.dot(SUN_DIR)), 8) * 0.55;
        col = mix(col, [255, 246, 228], g);
      }
      img.data.set([...col, 255], (y * W + x) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Background, fog and environment map of the prototype. */
export function applySky(scene: THREE.Scene, renderer: THREE.WebGLRenderer): void {
  scene.background = skyTexture({ ground: false, glow: false });
  scene.fog = new THREE.Fog(
    new THREE.Color().setRGB(...(SKY.horizon.map((v) => v / 255) as Rgb), THREE.SRGBColorSpace),
    FOG_NEAR,
    FOG_FAR,
  );
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envSource = skyTexture({ ground: true, glow: true });
  scene.environment = pmrem.fromEquirectangular(envSource).texture;
  scene.environmentIntensity = 0.8;
  envSource.dispose();
  pmrem.dispose();
}
