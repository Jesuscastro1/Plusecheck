/** Workspace metadata only. The working UI is in v4/. No diagnostic model is validated. */
export const project = {
  name: "PulseCheck",
  /** Phase 1 stays open until its held-out-unit gate is met. */
  phase: 1,
  diagnosticsAvailable: false,
  targetHost: "loud VM",
} as const;
