import { describe, expect, it } from "vitest"

import { analyzeFrames, withPhases } from "../src/analysis/analyze"
import { gradeTempo, tempoReading, type Metric } from "../src/analysis/metrics"
import { L, type Frame, type Point } from "../src/analysis/types"
import { makePlan } from "../src/coach/plan"
import { fixture, swingHeights, syntheticSwing } from "./helpers"

const metric = (metrics: Metric[], id: string) => metrics.find((m) => m.id === id)!

function analyse(frames: Frame[], view: "face-on" | "down-the-line" = "face-on") {
  const result = analyzeFrames(frames, view, "right")
  if (!result.ok) throw new Error(result.reason)
  return result.analysis
}

/** Puts the lead (left) elbow where the lead arm makes `angle` degrees, on every frame. */
function withLeadArm(frames: Frame[], angle: number): Frame[] {
  return frames.map((f) => {
    const pts = f.pts!.map((p) => ({ ...p }))
    const s = pts[L.leftShoulder]
    const w = pts[L.leftWrist]
    const half = Math.hypot(w.x - s.x, w.y - s.y) / 2
    const h = half / Math.tan(((angle / 2) * Math.PI) / 180)
    const mx = (s.x + w.x) / 2
    const my = (s.y + w.y) / 2
    // Always the same perpendicular to shoulder→wrist, so the elbow never flips
    // sides from one frame to the next (the track is smoothed across frames)
    const nx = -(w.y - s.y) / (2 * half || 1)
    const ny = (w.x - s.x) / (2 * half || 1)
    pts[L.leftElbow] = { x: mx + nx * h, y: my + ny * h, v: 1 } as Point
    return { ...f, pts }
  })
}

const m = (id: string, fault: string, status: "ok" | "work", extra: Partial<Metric> = {}) =>
  ({ id, label: id, display: "", value: "", unit: "", target: "", status, why: "", fault, phase: "top", confidence: "measured", ...extra }) as Metric

describe("tempo carries its frame rate and a ± range", () => {
  it("reads 3 : 1 at 30 fps with about ± 0.6, from 9 frames in the downswing", () => {
    const a = analyse(syntheticSwing())
    const t = tempoReading(a.times, a.phases)
    expect(t.fps).toBeCloseTo(30, 0)
    expect(t.downFrames).toBeGreaterThanOrEqual(8)
    expect(t.downFrames).toBeLessThanOrEqual(11)
    expect(t.plusMinus).toBeGreaterThan(0.3)
    expect(t.plusMinus).toBeLessThan(0.8)
  })

  it("narrows the range at 120 fps", () => {
    const frames = swingHeights({ back: 108, down: 36, still: 60 }).map((y, i) => ({
      t: i / 120,
      pts: syntheticSwing()[0].pts!.map((p, k) => (k === L.leftWrist || k === L.rightWrist ? { ...p, y } : p)),
    }))
    const a = analyse(frames)
    expect(tempoReading(a.times, a.phases).plusMinus).toBeLessThan(0.2)
  })

  it("puts the fps, the frames and the ± in the readout", () => {
    const tempo = metric(analyse(syntheticSwing()).metrics, "tempo")
    expect(tempo.unit).toMatch(/±\s?0\.\d/)
    expect(tempo.note).toMatch(/30 fps/)
    expect(tempo.note).toMatch(/frames in the downswing/)
    expect(tempo.why).toMatch(/hands/i)
  })

  it("only says 'work on this' when the whole ± range misses the target", () => {
    expect(gradeTempo(1.8, 0.8)).toBe("ok")
    expect(gradeTempo(1.8, 0.1)).toBe("work")
    expect(gradeTempo(3.0, 0.1)).toBe("good")
    expect(gradeTempo(4.6, 0.2)).toBe("work")
  })
})

describe("shoulder turn is a band, never the main fix", () => {
  it("reads short, half or full with no degrees, marked rough", () => {
    const turn = metric(analyse(fixture("sample-face-on")).metrics, "turn")
    expect(["Short", "Half", "Full"]).toContain(turn.value)
    expect(turn.value + turn.display + turn.unit).not.toMatch(/°/)
    expect(turn.confidence).toBe("rough")
  })

  it("is never picked as the priority fix", () => {
    const turn = m("turn", "short-turn", "work", { confidence: "rough", canLead: false })
    expect(makePlan([turn]).first).toBeNull()
    expect(makePlan([turn]).later.map((x) => x.id)).toEqual(["turn"])
    expect(makePlan([turn, m("head-sway", "head-sway", "ok")]).first?.metric.id).toBe("head-sway")
  })
})

describe("lead arm is rough and flags only big bends", () => {
  it("calls a 128° arm close and a 105° arm a fault, with a rough number", () => {
    const close = metric(analyse(withLeadArm(syntheticSwing(), 128)).metrics, "lead-arm")
    expect(close.status).toBe("ok")
    expect(close.confidence).toBe("rough")
    expect(close.value).toMatch(/^~\d+°$/)
    const bent = metric(analyse(withLeadArm(syntheticSwing(), 105)).metrics, "lead-arm")
    expect(bent.status).toBe("work")
  })

  it("can lead the plan only when the bend is big", () => {
    expect(makePlan([m("lead-arm", "lead-arm-bent", "ok", { confidence: "rough" })]).first).toBeNull()
    expect(makePlan([m("lead-arm", "lead-arm-bent", "work", { confidence: "rough" })]).first?.metric.id).toBe("lead-arm")
  })
})

describe("finish and knee labels say only what 2D can see", () => {
  it("names the finish 'over lead foot' and never claims weight", () => {
    const finish = metric(analyse(fixture("sample-face-on")).metrics, "finish")
    expect(finish.label).toBe("Finish over lead foot")
    expect(`${finish.value} ${finish.display} ${finish.unit} ${finish.target} ${finish.why}`).not.toMatch(/weight/i)
  })

  it("measures the trail knee down the line and calls the hidden lead knee rough", () => {
    const knee = metric(analyse(fixture("sample-down-the-line"), "down-the-line").metrics, "knee-flex")
    expect(knee.unit).toMatch(/trail knee/i)
    expect(knee.note).toMatch(/lead knee/i)
    expect(knee.note).toMatch(/rough/i)
  })
})

describe("nudging the address and finish markers", () => {
  it("re-measures with the moved marker", () => {
    const a = analyse(syntheticSwing())
    const moved = withPhases(a, { ...a.phases, address: a.phases.address - 6 })!
    expect(moved.phases.address).toBe(a.phases.address - 6)
    const before = tempoReading(a.times, a.phases).ratio
    const after = tempoReading(moved.times, moved.phases).ratio
    expect(after).toBeGreaterThan(before)
    expect(metric(moved.metrics, "tempo").value).not.toBe(metric(a.metrics, "tempo").value)
  })

  it("refuses markers out of order", () => {
    const a = analyse(syntheticSwing())
    expect(withPhases(a, { ...a.phases, address: a.phases.top })).toBeNull()
    expect(withPhases(a, { ...a.phases, finish: a.phases.impact })).toBeNull()
    expect(withPhases(a, { ...a.phases, finish: a.times.length })).toBeNull()
  })
})
