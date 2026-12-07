// Sizes of the planner's safety checks, as in src/planning/astar_planner.py, for the ego's
// footprint and the clearance line of the charts.

/** Ego box used by the planner's evaluation (m). */
export const EGO_BOX = { length: 4.88, width: 2.02 };
/** Centre-to-centre distance below which the planner counts a clearance violation (m). */
export const CLEARANCE_RADIUS = 3.5;
