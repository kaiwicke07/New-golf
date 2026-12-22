import { describe, expect, it } from "vitest"

import { analyzeFrames, withPhases, type Analysis } from "../src/analysis/analyze"
import { tempoReading } from "../src/analysis/metrics"
import { sameImage } from "../src/analysis/setup"
import { L, type Frame, type View } from "../src/analysis/types"
import { fixture, syntheticSwing, type FixtureName } from "./helpers"

const SAMPLE_SIZE = { width: 270, height: 480 }

function analyse(frames: Frame[], view: View, opts: Parameters<typeof analyzeFrames>[3] = {}): Analysis {
  const result = analyzeFrames(frames, view, "right", opts)
  if (!result.ok) throw new Error(result.reason)
  return result.analysis
}
const item = (a: Analysis, id: string) => a.setup.items.find((i) => i.id === id)!
const metric = (a: Analysis, id: string) => a.metrics.find((m) => m.id === id)
const hidden = (a: Analysis) => a.hidden.map((h) => h.id)

/** Moves points of every frame, e.g. to narrow the shoulders or shift the feet. */
function edit(frames: Frame[], change: (pts: Frame["pts"] & object, i: number) => void): Frame[] {
  return frames.map((f, i) => {
    const pts = f.pts!.map((p) => ({ ...p }))
    change(pts, i)
    return { ...f, pts }
  })
}

describe("camera view", () => {
  it.each<[FixtureName, View]>([
    ["sample-face-on", "face-on"],
    ["sample-face-on-2", "face-on"],
    ["sample-down-the-line", "down-the-line"],
    ["sample-down-the-line-2", "down-the-line"],
  ])("reads %s as a square %s view", (name, view) => {
    const a = analyse(fixture(name), view, { size: SAMPLE_SIZE })
    expect(a.setup.detectedView).toBe(view)
    expect(a.setup.angle).toBe("square")
    expect(a.setup.viewMismatch).toBe(false)
    expect(item(a, "view").status).toBe("pass")
  })

  it("spots a down-the-line clip analysed as face-on and hides the face-on checks", () => {
    const a = analyse(fixture("sample-down-the-line"), "face-on", { size: SAMPLE_SIZE })
    expect(a.setup.viewMismatch).toBe(true)
    expect(a.setup.detectedView).toBe("down-the-line")
    expect(item(a, "view").status).toBe("warn")
    expect(hidden(a)).toEqual(expect.arrayContaining(["lead-arm", "head-sway", "hip-sway", "turn", "finish"]))
    expect(a.metrics.map((m) => m.id)).toEqual(["tempo", "head-height"])
  })

  it("hides shoulder turn and softens sway when the face-on camera is angled", () => {
    // Shoulders and hips look narrower: the camera is off to one side
    const frames = edit(syntheticSwing(), (pts) => {
      for (const [l, r] of [[L.leftShoulder, L.rightShoulder], [L.leftHip, L.rightHip]] as const) {
        const cx = (pts[l].x + pts[r].x) / 2
        pts[l].x = cx + (pts[l].x - cx) * 0.75
        pts[r].x = cx + (pts[r].x - cx) * 0.75
      }
    })
    const a = analyse(frames, "face-on")
    expect(a.setup.angle).toBe("angled")
    expect(item(a, "view").status).toBe("warn")
    expect(hidden(a)).toContain("turn")
    expect(metric(a, "head-sway")!.confidence).toBe("estimate")
    expect(metric(a, "hip-sway")!.confidence).toBe("estimate")
  })
})

describe("framing and size", () => {
  it("passes the sample face-on swing, which fills 36% of the frame", () => {
    const a = analyse(fixture("sample-face-on"), "face-on", { size: SAMPLE_SIZE })
    expect(item(a, "framing").status).toBe("pass")
    expect(item(a, "size").status).toBe("pass")
    expect(item(a, "size").detail).toMatch(/3\d%/)
  })

  it("warns when the golfer is small in the frame (first down-the-line sample: 27%)", () => {
    const a = analyse(fixture("sample-down-the-line"), "down-the-line", { size: SAMPLE_SIZE })
    expect(item(a, "size").status).toBe("warn")
  })

  it("hides the finish and warns when the feet are out of the frame", () => {
    // Ankles at y=780 in a 760-high frame
    const a = analyse(syntheticSwing(), "face-on", { size: { width: 1000, height: 760 } })
    expect(item(a, "framing").status).toBe("warn")
    expect(item(a, "framing").detail).toMatch(/feet/i)
    expect(hidden(a)).toContain("finish")
  })

  it("leaves framing out when the frame size isn't known", () => {
    const a = analyse(syntheticSwing(), "face-on")
    expect(a.setup.items.map((i) => i.id)).not.toContain("framing")
  })
})

describe("tracking confidence gates each reading", () => {
  it("hides a reading whose joints were barely seen", () => {
    const a = analyse(edit(syntheticSwing(), (pts) => (pts[L.leftElbow].v = 0.2)), "face-on")
    expect(hidden(a)).toContain("lead-arm")
    expect(a.hidden.find((h) => h.id === "lead-arm")!.reason).toMatch(/lead elbow/i)
  })

  it("downgrades a reading whose joints were seen only faintly", () => {
    const a = analyse(edit(syntheticSwing(), (pts) => (pts[L.nose].v = 0.45)), "face-on")
    expect(metric(a, "head-sway")!.confidence).toBe("estimate")
    expect(metric(a, "head-height")!.confidence).toBe("estimate")
  })

  it("reports how much of the body was seen clearly", () => {
    expect(item(analyse(syntheticSwing(), "face-on"), "tracking").status).toBe("pass")
    const faint = analyse(edit(syntheticSwing(), (pts) => pts.forEach((p) => (p.v = 0.4))), "face-on")
    expect(item(faint, "tracking").status).toBe("warn")
  })

  it("keeps the gates when a marker is moved", () => {
    const a = analyse(fixture("sample-down-the-line"), "face-on", { size: SAMPLE_SIZE })
    const moved = withPhases(a, { ...a.phases, address: a.phases.address - 2 })!
    expect(hidden(moved)).toEqual(hidden(a))
    expect(moved.setup.viewMismatch).toBe(true)
  })
})

describe("camera steady", () => {
  it("passes the sample swings", () => {
    for (const [name, view] of [["sample-face-on", "face-on"], ["sample-down-the-line", "down-the-line"]] as const) {
      expect(item(analyse(fixture(name), view), "steady").status).toBe("pass")
    }
  })

  it("warns when both feet slide across the screen", () => {
    const frames = edit(syntheticSwing(), (pts, i) => {
      for (const k of [L.leftAnkle, L.rightAnkle]) pts[k].x += i * 2
    })
    expect(item(analyse(frames, "face-on"), "steady").status).toBe("warn")
  })
})

describe("frame rate, slow motion and tempo", () => {
  it("counts the frames in the downswing", () => {
    const a = analyse(syntheticSwing(), "face-on")
    expect(item(a, "frames").detail).toMatch(/\d+ frames in the downswing/)
    expect(item(a, "frames").status).toBe("pass")
  })

  it("warns when the downswing has too few frames", () => {
    const frames = syntheticSwing(15, { back: 14, down: 4, still: 8 })
    expect(item(analyse(frames, "face-on"), "frames").status).toBe("warn")
  })

  it("tells you to trim a long clip, the only way to more frames at the 30 fps cap", () => {
    // 15 fps here stands for a clip over 8 s, which is sampled below 30 fps
    const slow = item(analyse(syntheticSwing(15, { back: 14, down: 4, still: 8 }), "face-on"), "frames")
    expect(slow.detail).toMatch(/Trim the clip/)
    expect(slow.detail).not.toMatch(/60 fps/)
    // At 30 fps there's nothing to trim
    const full = item(analyse(syntheticSwing(30, { back: 28, down: 7, still: 8 }), "face-on"), "frames")
    expect(full.detail).not.toMatch(/Trim the clip/)
  })

  it("says what fps the video really has when it was measured", () => {
    const a = analyse(syntheticSwing(), "face-on", { videoFps: 24 })
    expect(item(a, "frames").detail).toMatch(/24 fps/)
  })

  it("spots slow motion and won't let tempo lead the plan", () => {
    const a = analyse(fixture("sample-face-on"), "face-on")
    expect(a.setup.slowMotion).toBe(true)
    expect(item(a, "slow-motion").status).toBe("warn")
    const tempo = metric(a, "tempo")!
    expect(tempo.confidence).toBe("rough")
    expect(tempo.canLead).toBe(false)
    expect(tempo.note).toMatch(/slow motion/i)
  })

  it("never calls a slow-motion tempo a fault (second down-the-line sample reads 1.7 : 1)", () => {
    const tempo = metric(analyse(fixture("sample-down-the-line-2"), "down-the-line"), "tempo")!
    expect(tempo.status).not.toBe("work")
  })

  it("treats a real-time swing as real time", () => {
    const a = analyse(syntheticSwing(), "face-on")
    expect(a.setup.slowMotion).toBe(false)
    expect(a.setup.items.map((i) => i.id)).not.toContain("slow-motion")
  })

  it("widens the tempo ± when the hands pause at the top", () => {
    const plain = analyse(syntheticSwing(), "face-on")
    const paused = analyse(syntheticSwing(30, { pause: 8 }), "face-on")
    const pm = (a: Analysis) => tempoReading(a.times, a.phases, a.topSpread).plusMinus
    expect(pm(paused)).toBeGreaterThan(pm(plain) + 0.1)
  })
})

describe("duplicate frames", () => {
  it("treats identical pictures as the same frame and different ones as new", () => {
    const a = new Uint8ClampedArray(32 * 32 * 4).map((_, i) => (i * 7) % 255)
    expect(sameImage(a, a.slice())).toBe(true)
    const b = a.map((v) => Math.min(255, v + 6))
    expect(sameImage(a, b)).toBe(false)
  })
})
