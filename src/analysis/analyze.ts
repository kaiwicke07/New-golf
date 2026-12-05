import { measure, type Metric } from "./metrics"
import { findPhases } from "./phases"
import { cleanTrack } from "./series"
import { checkSetup, gate, type FrameSize, type Hidden, type SetupCheck } from "./setup"
import type { Frame, Hand, Phases, Point, View } from "./types"

export interface Analysis {
  view: View
  hand: Hand
  times: number[]
  track: Point[][]
  phases: Phases
  /** Half the length of the pause at the top, in seconds */
  topSpread: number
  /** The readings worth showing, each with how far to trust it */
  metrics: Metric[]
  /** Readings left out because the camera couldn't support them, and why */
  hidden: Hidden[]
  setup: SetupCheck
  size?: FrameSize
  videoFps?: number
}

export type AnalysisResult = { ok: true; analysis: Analysis } | { ok: false; reason: string }

export interface AnalyzeOptions {
  /** The video's size in pixels, for the framing checks */
  size?: FrameSize
  /** The video's own frame rate, when tracking measured it */
  videoFps?: number
}

/** Measures, checks the camera setup, then hides or softens what the setup can't support. */
function assess(base: Omit<Analysis, "metrics" | "hidden" | "setup">): Analysis {
  const { track, times, phases, view, hand, topSpread, size, videoFps } = base
  const all = measure({ track, times, phases, view, hand, topSpread })
  const setup = checkSetup({ track, times, phases, view, size, videoFps, topSpread })
  const { metrics, hidden } = gate(all, setup, track, phases, hand, view)
  return { ...base, metrics, hidden, setup }
}

/** From raw pose frames to phases and measurements. Pure, so it's tested without a browser. */
export function analyzeFrames(frames: Frame[], view: View, hand: Hand, opts: AnalyzeOptions = {}): AnalysisResult {
  const track = cleanTrack(frames)
  if (!track) {
    return {
      ok: false,
      reason: "Couldn't find a golfer in most of the clip. Make sure your whole body is in the frame and well lit.",
    }
  }
  const times = frames.map((f) => f.t)
  // Smoothed less, to place impact without the 5-frame average dragging it late
  const fine = cleanTrack(frames, 3) ?? track
  const found = findPhases(track, times, fine)
  if (!found.ok) return found
  return {
    ok: true,
    analysis: assess({ view, hand, times, track, phases: found.phases, topSpread: found.topSpread, ...opts }),
  }
}

/**
 * The same swing with moved phase markers (address and finish are the hardest
 * to find automatically, so the golfer can nudge them). Null when the markers
 * would be out of order.
 */
export function withPhases(a: Analysis, phases: Phases): Analysis | null {
  const { address, top, impact, finish } = phases
  if (!(address >= 0 && address < top - 1 && top < impact && impact < finish && finish < a.track.length)) return null
  return assess({ ...a, phases })
}
