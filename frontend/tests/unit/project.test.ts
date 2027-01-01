import { describe, expect, it } from "vitest";
import { project } from "../../src/lib/project";

describe("scaffold toolchain smoke test", () => {
  it("can import the TypeScript workspace without claiming diagnostic readiness", () => {
    expect(project.phase).toBe(1);
    expect(project.diagnosticsAvailable).toBe(false);
  });
});
