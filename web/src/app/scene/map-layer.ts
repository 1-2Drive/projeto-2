import { Scenario } from '../models/scenario.model';
import { buildCityMap } from '../sandbox/city3d/city-map-3d';
import { BuiltMap, updateSignals } from './built-map';
import { SceneRenderer } from './scene-renderer';

/**
 * The sandbox city in the scene, drawn as the prototype draws it (roads, sidewalks, parks,
 * furniture, trees, buildings), and its traffic lights over time.
 */
export class MapLayer {
  /** buildCity() takes no seed, so every run has the same city: built once, kept while the layer lives. */
  private built: BuiltMap | null = null;
  private scenario: Scenario | null = null;

  constructor(private readonly renderer: SceneRenderer) {}

  setScenario(scenario: Scenario | null): void {
    this.clear();
    this.scenario = scenario;
    if (!scenario) return;
    this.built ??= buildCityMap(scenario.city, this.renderer.renderer, this.renderer.materials);
    this.renderer.scene.add(this.built.group);
    this.renderer.occluders = this.built.occluders ?? [];
    // Ground just under the lowest lane, so it never shows through the road.
    this.renderer.ground.position.y = this.built.minZ - 0.05;
  }

  /** t in steps (fractional). */
  update(t: number): void {
    if (!this.built || !this.scenario) return;
    const step = Math.min(this.scenario.numSteps - 1, Math.max(0, Math.round(t)));
    updateSignals(this.built.heads, this.scenario.lights[step] ?? [], t);
  }

  /** Road height under (x, y), or null away from the roads (or without a city). */
  heightAt(x: number, y: number): number | null {
    return this.built?.heightAt(x, y) ?? null;
  }

  get signalCount(): number {
    return this.built?.heads.length ?? 0;
  }

  /** Lit lamp of each signal head, by lane id (for debugging and tests). */
  litLamps(): Record<number, string | null> {
    const out: Record<number, string | null> = {};
    for (const head of this.built?.heads ?? []) {
      const lit = (['red', 'yellow', 'green'] as const).find((k) => head.lamps[k].emissiveIntensity > 1);
      out[head.laneId] = lit ?? null;
    }
    return out;
  }

  private clear(): void {
    if (this.built) this.renderer.scene.remove(this.built.group);
    this.renderer.occluders = [];
  }

  dispose(): void {
    this.clear();
    this.built?.dispose();
    this.built = null;
  }
}
