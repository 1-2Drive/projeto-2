/**
 * The prediction the live planner uses for the moving vehicles: the
 * trained ML model, or constant velocity to compare. In the order of the toolbar buttons.
 */
export const PLAN_MODES = ['ml', 'cv'] as const;
export type PlanModeId = (typeof PLAN_MODES)[number];

export const MODE_LABELS: Record<PlanModeId, string> = {
  ml: 'ML',
  cv: 'CV',
};

/** Colour of each mode; the same values as the --mode-* tokens in styles.scss. */
export const MODE_COLORS: Record<PlanModeId, string> = {
  ml: '#10b981',
  cv: '#f97316',
};

/** Cameras of the prototype; cockpit is the driver seat (E key). */
export const CAMERAS = ['orbit', 'chase', 'top', 'cockpit'] as const;
export type CameraMode = (typeof CAMERAS)[number];

export const CAMERA_LABELS: Record<CameraMode, string> = {
  orbit: 'Orbit',
  chase: 'Chase',
  top: 'Top',
  cockpit: 'Driver seat',
};

/** Layers that can be shown or hidden. */
export const LAYERS = ['predictions', 'plans', 'uncertainty', 'footprint'] as const;
export type Layer = (typeof LAYERS)[number];
