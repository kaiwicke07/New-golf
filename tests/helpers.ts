import { readFileSync } from "node:fs"

import { L, type Frame, type Point } from "../src/analysis/types"

export const FPS = 30

/** A standing golfer facing the camera; only the hands (and optionally the head) move. */
export function body(hands: { x: number; y: number }, head = { x: 500, y: 200 }): Point[] {
  const pts: Point[] = Array.from({ length: 33 }, () => ({ x: 500, y: 500, v: 1 }))
  const set = (i: number, x: number, y: number) => (pts[i] = { x, y, v: 1 })
  set(L.nose, head.x, head.y)
  // Shoulders 0.73 of the torso wide, like a real face-on view (the sample is 0.70)
  set(L.leftShoulder, 580, 300)
  set(L.rightShoulder, 420, 300)
  set(L.leftElbow, 560, 380)
  set(L.rightElbow, 440, 380)
  set(L.leftHip, 540, 520)
  set(L.rightHip, 460, 520)
  set(L.leftKnee, 545, 650)
  set(L.rightKnee, 455, 650)
  set(L.leftAnkle, 550, 780)
  set(L.rightAnkle, 450, 780)
  set(L.leftWrist, hands.x + 8, hands.y)
  set(L.rightWrist, hands.x - 8, hands.y)
  return pts
}

/**
 * Hand heights for one swing: still at address, a backswing, a downswing, a finish, then still.
 * `gradual` eases the takeaway in from rest, as real swings do, instead of starting at full speed.
 */
export function swingHeights({ back = 27, down = 9, still = 15, pause = 0, follow = 12, gradual = false } = {}): number[] {
  const ys: number[] = []
  for (let i = 0; i < still; i++) ys.push(600)
  for (let i = 1; i <= back; i++) ys.push(600 - 400 * (gradual ? (i / back) ** 2 : i / back)) // backswing up to y=200
  for (let i = 0; i < pause; i++) ys.push(200) // a pause at the top
  for (let i = 1; i <= down; i++) ys.push(200 + (420 * i) / down) // downswing to y=620
  for (let i = 1; i <= follow; i++) ys.push(620 - (470 * i) / follow) // follow-through to y=150
  for (let i = 0; i < still; i++) ys.push(150)
  return ys
}

/** Still at address, a 0.9 s backswing, a 0.3 s downswing (3 : 1), a finish, then still. */
export function syntheticSwing(fps = FPS, opts?: Parameters<typeof swingHeights>[0]): Frame[] {
  return swingHeights(opts).map((y, i) => ({ t: i / fps, pts: body({ x: 500, y }) }))
}

export type FixtureName =
  | "sample-face-on"
  | "sample-down-the-line"
  | "sample-face-on-wrist-glitch"
  | "sample-face-on-2"
  | "sample-down-the-line-2"

/**
 * Real MediaPipe output for swings in the bundled sample clip (four slow-motion
 * swings: down the line 0–17 s, face-on 17–35 s, down the line 35–51 s,
 * face-on 51–68 s). The first two are the main fixtures.
 * - `sample-face-on-wrist-glitch`: the first face-on swing tracked again in
 *   headless Chrome (CPU); the lead wrist jumps off the club for four frames.
 * - `sample-face-on-2`: the hands move fastest in the finish, not the downswing.
 * - `sample-down-the-line-2`: the second down-the-line swing.
 */
export function fixture(name: FixtureName): Frame[] {
  return JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), "utf8")) as Frame[]
}
