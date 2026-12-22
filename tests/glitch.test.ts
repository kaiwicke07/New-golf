import { describe, expect, it } from "vitest"

import { analyzeFrames } from "../src/analysis/analyze"
import { L, type Frame } from "../src/analysis/types"
import { fixture, syntheticSwing } from "./helpers"

describe("a wrist that jumps off the club for a few frames", () => {
  // Slow motion with a pause at the top, like the real case: the jump is
  // faster than the real downswing and comes while the hands are still
  const slowMo = () => syntheticSwing(120, { back: 108, down: 36, still: 60, pause: 24, follow: 48 })

  // The real glitch threw the wrist about one torso length; this body's torso is 220 px
  it("doesn't move impact (synthetic: lead wrist thrown a torso length away at the top)", () => {
    const clean = analyzeFrames(slowMo(), "face-on", "right")
    if (!clean.ok) throw new Error(clean.reason)
    const top = clean.analysis.phases.top
    const frames: Frame[] = slowMo().map((f, i) => {
      if (i < top + 8 || i > top + 11) return f
      const pts = f.pts!.map((p) => ({ ...p }))
      pts[L.leftWrist] = { x: pts[L.leftWrist].x + 130, y: pts[L.leftWrist].y + 180, v: 0.8 }
      return { ...f, pts }
    })
    const result = analyzeFrames(frames, "face-on", "right")
    if (!result.ok) throw new Error(result.reason)
    expect(Math.abs(result.analysis.phases.impact - clean.analysis.phases.impact)).toBeLessThanOrEqual(1)
  })

  it("doesn't move impact on the real glitch (sample face-on swing tracked on the CPU)", () => {
    const result = analyzeFrames(fixture("sample-face-on-wrist-glitch"), "face-on", "right")
    if (!result.ok) throw new Error(result.reason)
    const { times, phases } = result.analysis
    // Same window as the GPU fixture: the club reaches the ball at ~26.7 s
    expect(times[phases.impact]).toBeGreaterThan(26.55)
    expect(times[phases.impact]).toBeLessThan(26.85)
    expect(times[phases.top]).toBeGreaterThan(23.5)
    expect(times[phases.top]).toBeLessThan(25.5)
  })
})

describe("hands that move fastest in the finish", () => {
  it("still finds impact in the downswing (second face-on sample swing)", () => {
    const result = analyzeFrames(fixture("sample-face-on-2"), "face-on", "right")
    if (!result.ok) throw new Error(result.reason)
    const { times, phases } = result.analysis
    // Checked frame by frame (30 fps): the driver reaches the teed ball at 61.40 s.
    // The hands are lowest at 61.18–61.25 s, just before, and impact is timed from
    // the hands, so it reads up to ~0.2 s of slow motion early (~0.02 s real time).
    expect(times[phases.impact]).toBeGreaterThan(61.1)
    expect(times[phases.impact]).toBeLessThan(61.45)
    expect(times[phases.top]).toBeGreaterThan(58)
    expect(times[phases.top]).toBeLessThan(60)
    expect(times[phases.address]).toBeLessThan(54)
    expect(times[phases.finish]).toBeGreaterThan(62.5)
  })

  it("finds the second down-the-line swing too", () => {
    const result = analyzeFrames(fixture("sample-down-the-line-2"), "down-the-line", "right")
    if (!result.ok) throw new Error(result.reason)
    const { times, phases } = result.analysis
    expect(times[phases.impact]).toBeGreaterThan(44.4)
    expect(times[phases.impact]).toBeLessThan(45)
    expect(times[phases.top]).toBeLessThan(times[phases.impact])
  })
})
