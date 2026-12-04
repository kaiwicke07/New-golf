import { describe, expect, it } from "vitest"

import { DRILLS, randomBlock, TARGETS } from "../src/coach/drills"

/** Body words a cue shouldn't be about: the research favours cues about the club, ball, ground or target. */
const BODY = /\b(hips?|shoulders?|arms?|elbows?|wrists?|hands?|knees?|legs?|head|chest|spine|back|weight|body|torso|core|belly|feet|foot)\b/i

describe("drills are written with external cues and two stages", () => {
  it("keeps all 14 drills", () => {
    expect(DRILLS).toHaveLength(14)
  })

  it("gives each drill one short cue about the club, ball, ground or target", () => {
    for (const d of DRILLS) {
      expect(d.cue, d.id).toBeTruthy()
      expect(d.cue.split(/\s+/).length, `${d.id}: "${d.cue}"`).toBeLessThanOrEqual(7)
      expect(d.cue, `${d.id}: "${d.cue}"`).not.toMatch(BODY)
    }
  })

  it("has a feel stage and a range stage, each with steps and reps, and a visible check", () => {
    for (const d of DRILLS) {
      expect(d.feel.steps.length, d.id).toBeGreaterThan(0)
      expect(d.feel.reps, d.id).toBeTruthy()
      expect(d.range.steps.length, d.id).toBeGreaterThan(0)
      expect(d.range.reps, d.id).toBeTruthy()
      expect(d.check, d.id).toBeTruthy()
    }
  })

  it("uses distinct cues", () => {
    expect(new Set(DRILLS.map((d) => d.cue)).size).toBe(DRILLS.length)
  })
})

describe("random-target block", () => {
  it("makes 10 shots that never repeat a target twice in a row", () => {
    for (let seed = 1; seed <= 50; seed++) {
      const block = randomBlock(seed)
      expect(block).toHaveLength(10)
      for (let i = 1; i < block.length; i++) expect(block[i].target).not.toBe(block[i - 1].target)
    }
  })

  it("changes club every shot too", () => {
    for (let seed = 1; seed <= 50; seed++) {
      const block = randomBlock(seed)
      for (let i = 1; i < block.length; i++) expect(block[i].club, `seed ${seed} shot ${i + 1}`).not.toBe(block[i - 1].club)
    }
  })

  it("uses every target at least three times", () => {
    for (let seed = 1; seed <= 50; seed++) {
      const block = randomBlock(seed)
      for (const t of TARGETS) expect(block.filter((s) => s.target === t).length, `seed ${seed} ${t}`).toBeGreaterThanOrEqual(3)
    }
  })

  it("is the same for the same seed and differs between seeds", () => {
    expect(randomBlock(7)).toEqual(randomBlock(7))
    const orders = new Set(Array.from({ length: 10 }, (_, s) => JSON.stringify(randomBlock(s + 1))))
    expect(orders.size).toBeGreaterThan(5)
  })
})
