/** Prediction source of a planning scene: the ML model (the app's choice) or constant velocity (internal fallback). */
export type PlanModeId = 'ml' | 'cv';

/** The two screens of the app. */
export const SCREENS = ['city', 'trip'] as const;
export type Screen = (typeof SCREENS)[number];
export const SCREEN_LABELS: Record<Screen, string> = { city: 'City', trip: 'Trip' };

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
