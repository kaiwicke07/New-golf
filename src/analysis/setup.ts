import type { Confidence, Metric } from "./metrics"
import { tempoReading } from "./metrics"
import { handsAt, torsoLength } from "./phases"
import { dist } from "./series"
import { L, sides, type Hand, type Phases, type Point, type View } from "./types"

export interface FrameSize {
  width: number
  height: number
}

export type CheckStatus = "pass" | "warn"
export type CheckId = "view" | "framing" | "size" | "tracking" | "frames" | "slow-motion" | "steady"

export interface SetupItem {
  id: CheckId
  label: string
  status: CheckStatus
  detail: string
}

export interface SetupCheck {
  items: SetupItem[]
  /** The view the body's shape on screen suggests */
  detectedView: View
  /** Square to the chest (face-on) or to the target line (down the line), or off at an angle */
  angle: "square" | "angled"
  /** The chosen view is clearly not the one in the video */
  viewMismatch: boolean
  slowMotion: boolean
  cutOff: { feet: boolean; head: boolean; handsAtTop: boolean }
}

/** A reading left out, and why. */
export interface Hidden {
  id: string
  label: string
  reason: string
}

/*
 * Thresholds, from the four swings in the sample clip and simple geometry.
 * Shoulder width over torso length at address is 0.70 face-on and 0.05–0.08
 * down the line; turning the camera 45° off face-on brings it to about 0.5.
 */
const FACE_ON_SQUARE = 0.55
const DTL_SQUARE = 0.2
/** Beyond these the chosen view is plainly the other one */
const LOOKS_DTL = 0.25
const LOOKS_FACE_ON = 0.45
/** Golfer height (nose to feet) as a share of the frame height */
const MIN_SIZE = 0.3
/** Share of key joints seen clearly (visibility ≥ 0.5) through the swing */
const MIN_SEEN = 0.7
const MIN_DOWN_FRAMES = 8
/**
 * Peak hand speed in torso lengths per second. Real-time swings reach roughly
 * 10–20 (the synthetic test swing: 6); the slow-motion sample swings stay near 2.
 */
const SLOW_MOTION_SPEED = 4.5
/** Both feet sliding more than this share of the torso on screen means the camera moved */
const MAX_FOOT_DRIFT = 0.2
/** Visibility below which a reading's joints count as unseen, or only faintly seen */
const HIDE_BELOW = 0.3
const SOFTEN_BELOW = 0.55

const KEY_JOINTS = [
  L.leftShoulder, L.rightShoulder, L.leftElbow, L.rightElbow, L.leftWrist, L.rightWrist,
  L.leftHip, L.rightHip, L.leftKnee, L.rightKnee, L.leftAnkle, L.rightAnkle,
]

export interface SetupInput {
  track: Point[][]
  times: number[]
  phases: Phases
  view: View
  size?: FrameSize
  /** The video's own frame rate, when tracking found it below the sampling rate */
  videoFps?: number
  topSpread?: number
}

const viewName = (v: View) => (v === "face-on" ? "face-on" : "down-the-line")

/** Looks at where the camera was and how well the golfer was seen. */
export function checkSetup({ track, times, phases, view, size, videoFps, topSpread = 0 }: SetupInput): SetupCheck {
  const items: SetupItem[] = []
  const torso = torsoLength(track) || 1
  const address = track[phases.address]
  const swing = track.slice(phases.address, phases.finish + 1)

  // View and angle, from how wide the shoulders look
  const ratio = dist(address[L.leftShoulder], address[L.rightShoulder]) / torso
  const detectedView: View = ratio >= (LOOKS_DTL + LOOKS_FACE_ON) / 2 ? "face-on" : "down-the-line"
  const viewMismatch = view === "face-on" ? ratio < LOOKS_DTL : ratio > LOOKS_FACE_ON
  const angle = (view === "face-on" ? ratio >= FACE_ON_SQUARE : ratio <= DTL_SQUARE) ? "square" : "angled"
  if (viewMismatch) {
    items.push({
      id: "view",
      label: "Camera view",
      status: "warn",
      detail: `This looks like a ${viewName(detectedView)} view, not ${viewName(view)}. The ${viewName(view)} checks are hidden.`,
    })
  } else if (angle === "angled") {
    items.push({
      id: "view",
      label: "Camera view",
      status: "warn",
      detail:
        view === "face-on"
          ? "Face-on, but the camera is at an angle. Shoulder turn is hidden and sway is an estimate. Face your chest straight on."
          : "Down the line, but the camera is at an angle. Posture angles are rough. Line the phone up with your hands and the target.",
    })
  } else {
    items.push({
      id: "view",
      label: "Camera view",
      status: "pass",
      detail: view === "face-on" ? "Face-on, square to your chest." : "Down the line, square to the target line.",
    })
  }

  // In the frame: feet and head at address and finish, hands at the top
  let cutOff = { feet: false, head: false, handsAtTop: false }
  if (size) {
    const inside = (p: Point) => p.x >= 0 && p.x <= size.width && p.y >= 0 && p.y <= size.height
    const ends = [address, track[phases.finish]]
    cutOff = {
      feet: ends.some((p) => !inside(p[L.leftAnkle]) || !inside(p[L.rightAnkle])),
      head: ends.some((p) => !inside(p[L.nose]) || p[L.nose].y < torso * 0.25),
      handsAtTop: !inside(handsAt(track[phases.top])),
    }
    const missing = [cutOff.feet && "feet", cutOff.head && "head", cutOff.handsAtTop && "hands at the top"].filter(Boolean)
    items.push({
      id: "framing",
      label: "In the frame",
      status: missing.length ? "warn" : "pass",
      detail: missing.length
        ? `Your ${missing.join(" and ")} ${missing.length > 1 ? "are" : "is"} out of the frame. Step back or tilt the phone so all of you fits, with room above for the club.`
        : "Your whole body stays in the frame.",
    })

    const height = Math.max(address[L.leftAnkle].y, address[L.rightAnkle].y) - address[L.nose].y
    const share = height / size.height
    items.push({
      id: "size",
      label: "Size in the frame",
      status: share >= MIN_SIZE ? "pass" : "warn",
      detail:
        share >= MIN_SIZE
          ? `You fill ${Math.round(share * 100)}% of the frame's height.`
          : `You fill only ${Math.round(share * 100)}% of the frame's height, so joints are harder to place. Move the phone closer, about 3 m away.`,
    })
  }

  // How clearly the joints were seen through the swing
  let seen = 0
  for (const p of swing) for (const k of KEY_JOINTS) if (p[k].v >= 0.5) seen++
  const seenShare = seen / (swing.length * KEY_JOINTS.length || 1)
  items.push({
    id: "tracking",
    label: "Tracking",
    status: seenShare >= MIN_SEEN ? "pass" : "warn",
    detail:
      seenShare >= MIN_SEEN
        ? `${Math.round(seenShare * 100)}% of your joints were seen clearly through the swing.`
        : `Only ${Math.round(seenShare * 100)}% of your joints were seen clearly. Better light, and clothes that stand out from the background, help.`,
  })

  // Frames: how finely the downswing was sampled
  const tempo = tempoReading(times, phases, topSpread)
  const fpsText = videoFps
    ? `Your video has about ${Math.round(videoFps)} fps.`
    : `Sampled at ${Math.round(tempo.fps)} fps.`
  // Clips are sampled at up to 30 fps, and only clips over 8 s (240 frames) get fewer
  const advice = tempo.fps < 29 ? " Trim the clip to just the swing (8 seconds or less) so every frame is used." : ""
  items.push({
    id: "frames",
    label: "Frame rate",
    status: tempo.downFrames >= MIN_DOWN_FRAMES ? "pass" : "warn",
    detail:
      tempo.downFrames >= MIN_DOWN_FRAMES
        ? `${tempo.downFrames} frames in the downswing. ${fpsText}`
        : `Only ${tempo.downFrames} frames in the downswing, so tempo is rough. ${fpsText}${advice}`,
  })

  // Slow motion: the hands are far slower than any real-time swing
  let peak = 0
  for (let i = phases.top + 1; i <= phases.impact && i < track.length - 1; i++) {
    const dt = times[i + 1] - times[i - 1] || 1
    peak = Math.max(peak, dist(handsAt(track[i - 1]), handsAt(track[i + 1])) / torso / dt)
  }
  const slowMotion = peak > 0 && peak < SLOW_MOTION_SPEED
  if (slowMotion) {
    items.push({
      id: "slow-motion",
      label: "Slow motion",
      status: "warn",
      detail:
        "This looks like slow motion. Many slow-motion clips play the start and end at normal speed (iPhone does by default), which skews tempo, so tempo is marked rough. For a true tempo, slow the whole clip evenly or film at normal speed.",
    })
  }

  // Camera steady: both feet stay put on screen from address to impact
  const impact = track[phases.impact]
  const drift = Math.min(dist(address[L.leftAnkle], impact[L.leftAnkle]), dist(address[L.rightAnkle], impact[L.rightAnkle])) / torso
  items.push({
    id: "steady",
    label: "Camera steady",
    status: drift <= MAX_FOOT_DRIFT ? "pass" : "warn",
    detail:
      drift <= MAX_FOOT_DRIFT
        ? "The camera held still."
        : "Your feet moved on screen, so the camera probably moved. Prop the phone up rather than holding it.",
  })

  return { items, detectedView, angle, viewMismatch, slowMotion, cutOff }
}

const FACE_ON_ONLY = ["lead-arm", "head-sway", "hip-sway", "turn", "finish"]
const DTL_ONLY = ["posture", "spine-kept", "hip-depth", "knee-flex"]

/** Which joints each reading depends on, at which moments. */
function jointsFor(id: string, hand: Hand): { parts: [string, number[]][]; at: (keyof Phases)[] } | null {
  const s = sides(hand)
  const hands: [string, number[]] = ["hands", [L.leftWrist, L.rightWrist]]
  const head: [string, number[]] = ["head", [L.nose]]
  const hips: [string, number[]] = ["hips", [L.leftHip, L.rightHip]]
  const shoulders: [string, number[]] = ["shoulders", [L.leftShoulder, L.rightShoulder]]
  switch (id) {
    case "tempo":
      return { parts: [hands], at: ["address", "top", "impact"] }
    case "head-height":
    case "head-sway":
      return { parts: [head], at: ["address", "impact"] }
    case "lead-arm":
      return { parts: [["lead shoulder", [s.leadShoulder]], ["lead elbow", [s.leadElbow]], ["lead wrist", [s.leadWrist]]], at: ["top"] }
    case "hip-sway":
      return { parts: [hips], at: ["address", "top"] }
    case "turn":
      return { parts: [shoulders], at: ["address", "top"] }
    case "finish":
      return { parts: [hips, ["lead ankle", [s.leadAnkle]]], at: ["finish"] }
    case "posture":
      return { parts: [shoulders, hips], at: ["address"] }
    case "spine-kept":
      return { parts: [shoulders, hips], at: ["address", "impact"] }
    case "hip-depth":
      return { parts: [hips, hands], at: ["address", "impact"] }
    case "knee-flex":
      return { parts: [["trail hip", [s.trailHip]], ["trail knee", [s.trailKnee]], ["trail ankle", [s.trailAnkle]]], at: ["address"] }
    default:
      return null
  }
}

const SOFTER: Record<Confidence, Confidence> = { measured: "estimate", estimate: "rough", rough: "rough" }

/**
 * Hides or softens each reading by what the camera could really see: the
 * view, the angle, what was out of the frame, and how clearly that reading's
 * own joints were tracked.
 */
export function gate(
  metrics: Metric[],
  check: SetupCheck,
  track: Point[][],
  phases: Phases,
  hand: Hand,
  view: View,
): { metrics: Metric[]; hidden: Hidden[] } {
  const hidden: Hidden[] = []
  const shown: Metric[] = []
  const hide = (m: Metric, reason: string) => hidden.push({ id: m.id, label: m.label, reason })
  const otherView = view === "face-on" ? FACE_ON_ONLY : DTL_ONLY

  // Mean visibility of a group of joints in the frames around a moment; a
  // pair (the wrists, the hips) counts as seen when either one is
  const visibility = (joints: number[], at: keyof Phases) => {
    let sum = 0
    let count = 0
    for (let i = Math.max(0, phases[at] - 2); i <= Math.min(track.length - 1, phases[at] + 2); i++) {
      sum += Math.max(...joints.map((k) => track[i][k].v))
      count++
    }
    return count ? sum / count : 0
  }

  for (const original of metrics) {
    let m = { ...original }
    if (check.viewMismatch && otherView.includes(m.id)) {
      hide(m, `The camera looks ${viewName(check.detectedView)}, and this needs a ${viewName(view)} view.`)
      continue
    }
    if (check.angle === "angled" && view === "face-on") {
      if (m.id === "turn") {
        hide(m, "Shoulder turn needs a camera square to your chest.")
        continue
      }
      if (m.id === "head-sway" || m.id === "hip-sway") m.confidence = "estimate"
    }
    if (check.angle === "angled" && view === "down-the-line") {
      if (m.id === "posture" || m.id === "spine-kept") m.confidence = "rough"
      if (m.id === "hip-depth") m.confidence = "estimate"
    }
    if (check.cutOff.feet && (m.id === "finish" || m.id === "knee-flex")) {
      hide(m, "Your feet are out of the frame.")
      continue
    }
    if (check.cutOff.head && (m.id === "head-height" || m.id === "head-sway")) {
      hide(m, "Your head is out of the frame.")
      continue
    }
    if (m.id === "tempo" && (check.cutOff.handsAtTop || check.slowMotion)) {
      m = { ...m, confidence: "rough" }
      if (check.slowMotion) {
        // Can't be trusted, so it's never the main fix and never called a fault
        m.canLead = false
        if (m.status === "work") m.status = "ok"
        m.note = `${m.note ?? ""} Slow motion: tempo is off if the clip speeds up at the start or end.`.trim()
      }
    }

    // How clearly this reading's own joints were seen
    const uses = jointsFor(m.id, hand)
    if (uses) {
      let worst: [string, number] = ["", 1]
      for (const [name, joints] of uses.parts) {
        const v = Math.min(...uses.at.map((at) => visibility(joints, at)))
        if (v < worst[1]) worst = [name, v]
      }
      if (worst[1] < HIDE_BELOW) {
        hide(m, `Your ${worst[0]} couldn't be seen clearly enough.`)
        continue
      }
      if (worst[1] < SOFTEN_BELOW) m.confidence = SOFTER[m.confidence]
    }
    shown.push(m)
  }
  return { metrics: shown, hidden }
}

/**
 * Two video frames drawn small (RGBA) are the same picture: a seek that
 * landed on a frame already seen, because the video has fewer frames per
 * second than were sampled.
 */
export function sameImage(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  if (a.length !== b.length) return false
  let diff = 0
  for (let i = 0; i < a.length; i += 4) diff += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])
  // Decoding the same frame twice gives the same pixels; two real frames,
  // even of a still scene, differ at least a little
  return diff / ((a.length / 4) * 3) < 0.05
}
