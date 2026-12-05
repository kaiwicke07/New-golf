import { describe, expect, it } from "vitest"

import { analyzeFrames } from "../src/analysis/analyze"
import { tempoReading } from "../src/analysis/metrics"
import { findPhases } from "../src/analysis/phases"
import { cleanTrack, movingAverage } from "../src/analysis/series"
import { syntheticSwing } from "./helpers"

/** Phases the way the app finds them: the 5-frame track, plus the 3-frame one for impact. */
function phasesOf(opts: Parameters<typeof syntheticSwing>[1]) {
  const frames = syntheticSwing(30, opts)
  const result = findPhases(cleanTrack(frames)!, frames.map((f) => f.t), cleanTrack(frames, 3)!)
  if (!result.ok) throw new Error(result.reason)
  return result.phases
}

// Frame numbers in the synthetic swing: still 0–14, backswing 15–41 (hands
// highest at 41), downswing 42–50 (hands lowest at 50), unless a pause at the
// top pushes the downswing later.
describe("phase rules checked against GolfDB", () => {
  it("puts address where a slow takeaway starts, not partway into it", () => {
    // The takeaway eases in from rest, so the first frames barely move. The
    // old rule waited for clear movement and landed 2 frames late here.
    const { address } = phasesOf({ gradual: true })
    expect(address).toBeGreaterThanOrEqual(13)
    expect(address).toBeLessThanOrEqual(15)
  })

  it("reads a 3 : 1 tempo on a swing that starts slowly", () => {
    const frames = syntheticSwing(30, { gradual: true })
    const result = analyzeFrames(frames, "face-on", "right")
    expect(result.ok).toBe(true)
    if (!result.ok) return
    const { ratio } = tempoReading(result.analysis.times, result.analysis.phases)
    expect(ratio).toBeGreaterThan(2.6)
    expect(ratio).toBeLessThan(3.4)
  })

  it("finds impact at the bottom when the hands move fastest just after it", () => {
    // A quick follow-through: the fastest frame with the hands below the
    // shoulders comes after impact, so the search has to look back from it
    const { impact } = phasesOf({ follow: 5 })
    expect(impact).toBeGreaterThanOrEqual(49)
    expect(impact).toBeLessThanOrEqual(51)
  })

  it("puts top late in a pause, where the club turns", () => {
    // Hands at the top from frame 41 to 50
    const { top } = phasesOf({ pause: 9 })
    expect(top).toBeGreaterThanOrEqual(46)
    expect(top).toBeLessThanOrEqual(50)
  })
})

describe("movingAverage", () => {
  it("averages a centred window and what's there at the ends", () => {
    expect(movingAverage([0, 0, 5, 0, 0], 3)).toEqual([0, 5 / 3, 5 / 3, 5 / 3, 0])
    expect(movingAverage([1, 2, 3], 5)).toEqual([2, 2, 2])
    expect(movingAverage([4, 8], 1)).toEqual([4, 8])
  })
})
