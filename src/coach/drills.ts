import type { Fault } from "../analysis/metrics"

/** One stage of a drill: what to do, and how much of it. */
export interface Stage {
  steps: string[]
  reps: string
}

export interface Drill {
  id: string
  name: string
  /** What it fixes, in a few words */
  fixes: string
  faults: Fault[]
  /** What you need */
  kit: string
  /**
   * One short cue about the club, ball, ground or target rather than a body
   * part, short enough to say out loud. Studies favour these "external" cues,
   * though the measured effect is modest.
   */
  cue: string
  /** Stage 1, at home or before hitting balls: slow, no ball or a soft one */
  feel: Stage
  /** Stage 2, on the range with a ball */
  range: Stage
  /** How you know it's working: something you can see, hear or film */
  check: string
}

/** A free drill library. Each drill is a common, widely taught exercise, written out step by step. */
export const DRILLS: Drill[] = [
  {
    id: "count-tempo",
    name: "Swing to a count",
    fixes: "A rushed or slow rhythm",
    faults: ["tempo-quick", "tempo-slow"],
    kit: "Any club",
    cue: "Count three, ball on four",
    feel: {
      steps: [
        "Count out loud at an even, quick pace: \"one, two, three\" as the club goes back, \"four\" as it passes the ball.",
        "Three counts back and one down is the 3 : 1 rhythm. Keep the counts evenly spaced.",
        "Make swings without a ball until the club brushes the grass on \"four\" every time.",
      ],
      reps: "2 sets of 10 swings",
    },
    range: {
      steps: [
        "Hit five balls counting out loud, then five counting in your head.",
        "If a shot comes out of rhythm, make one practice swing to the count before the next ball.",
      ],
      reps: "3 sets of 10 balls",
    },
    check: "Film five swings: the tempo reads about the same every time, even if it isn't exactly 3 : 1.",
  },
  {
    id: "pause-at-top",
    name: "Pause at the top",
    fixes: "Rushing from the top",
    faults: ["tempo-quick"],
    kit: "A mid iron",
    cue: "Let the club settle",
    feel: {
      steps: [
        "Swing to the top and hold it until the club stops moving. Say \"one\" out loud.",
        "Push the ground with your lead foot to start down, and swing through to a full finish.",
        "No ball yet: make the swish of the club happen past where the ball would be.",
      ],
      reps: "10 swings",
    },
    range: {
      steps: [
        "Hit half-speed shots with the same pause at the top.",
        "Build to about 80% speed, keeping the pause, then try a few with only a tiny pause.",
      ],
      reps: "2 sets of 10 balls",
    },
    check: "Contact sounds the same shot after shot, and the ball starts on your line.",
  },
  {
    id: "pump-drill",
    name: "Pump drill",
    fixes: "A slow, hesitant transition",
    faults: ["tempo-slow"],
    kit: "A mid iron",
    cue: "Pump, pump, swish",
    feel: {
      steps: [
        "Swing to the top.",
        "Start down until the shaft is level with the ground, then go back to the top.",
        "Do that pump once more, then swing all the way through without stopping.",
      ],
      reps: "10 swings",
    },
    range: {
      steps: [
        "Tee the ball up and do the same two pumps, then hit it.",
        "Then hit balls with one pump, then with none, keeping the same flowing change of direction.",
      ],
      reps: "10 balls with pumps, 10 without",
    },
    check: "The swish of the club is loudest after the ball, not at the top.",
  },
  {
    id: "wall-head",
    name: "Steady head against the wall",
    fixes: "Head moving sideways",
    faults: ["head-sway", "head-height"],
    kit: "A wall and a cushion at home; a tee at the range",
    cue: "Keep the cushion pinned",
    feel: {
      steps: [
        "Take your golf posture with the top of your head resting lightly on a cushion held against a wall.",
        "Cross your arms on your chest and turn back and through.",
        "Keep the same light pressure on the cushion the whole time: don't let it drop or squash.",
      ],
      reps: "3 sets of 10 turns",
    },
    range: {
      steps: [
        "With the sun behind you, push a tee into the ground where the shadow of your cap falls at address.",
        "Hit half shots keeping that shadow on the tee until the ball is gone.",
        "No sun? Film five swings and check the dashed head circle in the replay.",
      ],
      reps: "15 balls",
    },
    check: "The shadow stays on the tee, or your head stays inside the circle in the replay.",
  },
  {
    id: "eyes-on-spot",
    name: "Eyes on a spot",
    fixes: "Head rising or dipping",
    faults: ["head-height"],
    kit: "A tee or coin",
    cue: "See the coin after impact",
    feel: {
      steps: [
        "Put a coin on the floor or mat and make half swings over it.",
        "Keep seeing the coin until the club has swung well past it.",
      ],
      reps: "10 half swings",
    },
    range: {
      steps: [
        "Put a coin or tee a few centimetres in front of the ball, on the target side.",
        "Keep looking at the coin through impact, until the ball is gone.",
        "Start with half swings, then build to full ones.",
      ],
      reps: "15 balls",
    },
    check: "Your divot starts at the coin, not behind the ball.",
  },
  {
    id: "alignment-stick-hip",
    name: "Stick at the trail hip",
    fixes: "Hips sliding away in the backswing",
    faults: ["hip-sway"],
    kit: "An alignment stick or umbrella",
    cue: "Don't touch the stick",
    feel: {
      steps: [
        "Push a stick into the ground just outside your trail hip, standing straight up, so it almost touches your trouser pocket.",
        "Make slow backswings without touching it: turn your pocket away from the stick instead of into it.",
      ],
      reps: "3 sets of 10 backswings",
    },
    range: {
      steps: [
        "Leave the stick in place and hit shots at about 70% speed.",
        "Then hit a few at full speed, still missing the stick.",
      ],
      reps: "10 balls at 70%, 5 at full speed",
    },
    check: "The stick never wobbles.",
  },
  {
    id: "feet-together",
    name: "Feet together",
    fixes: "Swaying and poor balance",
    faults: ["hip-sway", "head-sway", "finish-balance"],
    kit: "A short iron",
    cue: "Hold the finish till it lands",
    feel: {
      steps: [
        "Stand with your shoes touching.",
        "Make half swings without a ball and hold each finish for three seconds.",
      ],
      reps: "10 swings",
    },
    range: {
      steps: [
        "Shoes still touching, hit easy three-quarter shots.",
        "If you wobble, slow down until you can hold every finish.",
      ],
      reps: "15 balls",
    },
    check: "You can hold every finish until the ball lands, without taking a step.",
  },
  {
    id: "towel-arms",
    name: "Towel under the arms",
    fixes: "Arms and body out of sync",
    faults: ["lead-arm-bent", "short-turn"],
    kit: "A small towel or a headcover",
    cue: "Keep the towel trapped",
    feel: {
      steps: [
        "Tuck a small towel under both armpits.",
        "Make half swings, waist high to waist high, without letting it drop.",
      ],
      reps: "3 sets of 10 half swings",
    },
    range: {
      steps: [
        "Keep the towel in and hit half shots with a short iron.",
        "Take it out and hit three shots trying to repeat the same connected swing.",
      ],
      reps: "15 balls with the towel, 5 without",
    },
    check: "The towel stays put and the half shots fly straight.",
  },
  {
    id: "lead-arm-only",
    name: "Lead arm only",
    fixes: "A bent lead arm at the top",
    faults: ["lead-arm-bent"],
    kit: "A short iron, gripped down",
    cue: "Swing the clubhead wide",
    feel: {
      steps: [
        "Hold the club in your lead hand only, gripped down a few centimetres.",
        "Swing back until the shaft points up, letting the clubhead travel as far from you as it can.",
        "Swing through to the same height on the other side.",
      ],
      reps: "3 sets of 10 swings",
    },
    range: {
      steps: [
        "Make two one-handed rehearsals, then grip with both hands and hit a ball copying the same wide arc.",
      ],
      reps: "15 balls",
    },
    check: "The rehearsals and the real swing brush the grass in the same spot.",
  },
  {
    id: "cross-arm-turn",
    name: "Club across the chest",
    fixes: "A short shoulder turn",
    faults: ["short-turn"],
    kit: "A club",
    cue: "Point the shaft past the ball",
    feel: {
      steps: [
        "Hold a club across your chest with both arms crossed over it.",
        "Take your posture and turn back until the shaft points at the ball, or past it.",
        "Turn through until it points at the target.",
      ],
      reps: "3 sets of 10 turns",
    },
    range: {
      steps: [
        "Before each ball, rehearse one turn with the club across your chest, pointing the shaft past the ball.",
        "Then hit, making the same unhurried turn.",
      ],
      reps: "15 balls",
    },
    check: "The shaft points past the ball in every rehearsal, and the shots feel unhurried.",
  },
  {
    id: "hold-finish",
    name: "Hold the finish",
    fixes: "Hanging back at the finish",
    faults: ["finish-balance"],
    kit: "Any club",
    cue: "Buckle to the target, freeze",
    feel: {
      steps: [
        "Swing to a full finish and freeze for three seconds.",
        "Check: belt buckle facing the target, trail shoe up on its toe.",
      ],
      reps: "10 swings",
    },
    range: {
      steps: [
        "Hold every finish until the ball lands.",
        "If you wobble, swing a little slower on the next one.",
      ],
      reps: "Every ball of a practice session",
    },
    check: "Your trail shoe is up on its toe and you could hold the pose for a photo.",
  },
  {
    id: "step-drill",
    name: "Step through",
    fixes: "Hips staying behind the ball",
    faults: ["finish-balance"],
    kit: "A short iron",
    cue: "Step, then push the ground",
    feel: {
      steps: [
        "Start with your shoes together.",
        "As the club starts back, step your lead foot toward the target.",
        "Push the ground as that foot lands and swing through to a finish on it.",
      ],
      reps: "10 swings",
    },
    range: {
      steps: [
        "Tee the ball up and hit the same step-through shots at an easy pace.",
        "Then hit a few from your normal stance, keeping the same push toward the target.",
      ],
      reps: "10 balls stepping, 5 normal",
    },
    check: "You finish standing on the foot that stepped, and divots start in front of the ball.",
  },
  {
    id: "hips-to-wall",
    name: "Seat to the wall",
    fixes: "Early extension, standing up",
    faults: ["early-extension"],
    kit: "A wall or chair at home; your golf bag at the range",
    cue: "Keep the wall touching",
    feel: {
      steps: [
        "Take your posture with your seat just touching a wall (or a chair back) behind you.",
        "Turn back and keep the wall touching the trail side of your seat.",
        "Turn through so the wall touches the lead side, instead of moving away from it.",
      ],
      reps: "3 sets of 10 slow swings",
    },
    range: {
      steps: [
        "Stand your golf bag just behind your seat at address, touching it.",
        "Hit half shots that still touch the bag at impact, then build up to three-quarter shots.",
      ],
      reps: "15 balls",
    },
    check: "The bag is still touched at impact, or the posture-kept reading in the replay stays under 6°.",
  },
  {
    id: "setup-check",
    name: "Posture check",
    fixes: "Too upright or too hunched at address",
    faults: ["posture-upright", "posture-hunched", "knee-flex"],
    kit: "A club and a mirror or phone camera",
    cue: "Let the club tip slide down",
    feel: {
      steps: [
        "Stand tall holding the club flat against the front of your thighs.",
        "Tilt forward from the hips until the club tip slides down to just above your knees, keeping your back straight.",
        "Let your knees soften slightly, let your arms hang straight down, and grip the club there.",
        "Check side-on in a mirror: back straight, tilted forward, arms hanging under your shoulders.",
      ],
      reps: "5 times, until it feels normal",
    },
    range: {
      steps: [
        "Run through the same steps before every third ball.",
        "Film one swing from down the line and check the posture reading.",
      ],
      reps: "Before every third ball",
    },
    check: "Down the line, the posture reading is 30–50° and your arms hang straight down.",
  },
]

export const drillsFor = (fault: string) => DRILLS.filter((d) => d.faults.includes(fault as Fault))
export const drillById = (id: string) => DRILLS.find((d) => d.id === id)

/** The three targets of a random-target block: pick them at the range before you start. */
export const TARGETS = ["Left target", "Middle target", "Right target"] as const
export const CLUBS = ["Wedge", "7-iron", "Your longest club"] as const

export interface BlockShot {
  target: (typeof TARGETS)[number]
  club: (typeof CLUBS)[number]
}

/** A small seeded random generator (mulberry32), so a block can be shown again. */
function random(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * A random-target block: after the drill, 10 balls where the target and club
 * change every shot, like on the course. Mixing targets helps a change last
 * better than hitting the same shot over and over, though the effect is small.
 * Every target comes up at least three times; neither the target nor the
 * club is the same twice in a row.
 */
export function randomBlock(seed: number, shots = 10): BlockShot[] {
  const next = random(seed)
  const pick = <T>(list: readonly T[]) => list[Math.floor(next() * list.length)]
  const bag: BlockShot["target"][] = TARGETS.flatMap((t) => [t, t, t])
  while (bag.length < shots) bag.push(pick(TARGETS))
  // Shuffle until no target repeats back to back (a valid order always exists for 3+ targets)
  for (let tries = 0; tries < 200; tries++) {
    for (let i = bag.length - 1; i > 0; i--) {
      const j = Math.floor(next() * (i + 1))
      ;[bag[i], bag[j]] = [bag[j], bag[i]]
    }
    if (bag.every((t, i) => i === 0 || t !== bag[i - 1])) break
  }
  // A different club from the last shot, every shot
  let club: BlockShot["club"] | null = null
  return bag.map((target) => {
    club = pick(CLUBS.filter((c) => c !== club))
    return { target, club }
  })
}
