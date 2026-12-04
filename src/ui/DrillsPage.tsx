import { useMemo, useState } from "react"

import type { Fault } from "../analysis/metrics"
import { DRILLS, randomBlock, type Drill, type Stage } from "../coach/drills"

const GROUPS: { id: string; label: string; faults: Fault[] }[] = [
  { id: "all", label: "All drills", faults: [] },
  { id: "tempo", label: "Tempo", faults: ["tempo-quick", "tempo-slow"] },
  { id: "head", label: "Head", faults: ["head-sway", "head-height"] },
  { id: "hips", label: "Hips and sway", faults: ["hip-sway", "early-extension"] },
  { id: "arms", label: "Arms and turn", faults: ["lead-arm-bent", "short-turn"] },
  { id: "setup", label: "Setup", faults: ["posture-upright", "posture-hunched", "knee-flex"] },
  { id: "finish", label: "Balance and finish", faults: ["finish-balance"] },
]

function DrillStage({ n, title, where, stage }: { n: number; title: string; where: string; stage: Stage }) {
  return (
    <div className="drill-stage">
      <h4>
        <span className="drill-stage-n">{n}</span> {title} <span className="drill-stage-where">{where}</span>
      </h4>
      <ol>
        {stage.steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
      <p className="drill-reps">
        <b className="label">Reps</b> {stage.reps}
      </p>
    </div>
  )
}

export function DrillCard({ drill }: { drill: Drill }) {
  return (
    <article className="drill">
      <span className="label">Fixes {drill.fixes.toLowerCase()}</span>
      <h3>{drill.name}</h3>
      <p className="drill-cue">
        <span className="label">Cue</span> &ldquo;{drill.cue}&rdquo;
      </p>
      <DrillStage n={1} title="Feel it" where="at home, slow" stage={drill.feel} />
      <DrillStage n={2} title="On the range" where="with a ball" stage={drill.range} />
      <div className="drill-meta">
        <span>
          <b className="label">You need</b> {drill.kit}
        </span>
      </div>
      <p className="feel">Working when: {drill.check.charAt(0).toLowerCase() + drill.check.slice(1)}</p>
    </article>
  )
}

/** Stage 3 for any drill: a block of shots that changes target and club every ball. */
export function RandomBlock() {
  const [seed, setSeed] = useState(() => Math.floor(Math.random() * 2 ** 31))
  const shots = useMemo(() => randomBlock(seed), [seed])
  return (
    <section className="block" aria-labelledby="block-title">
      <div className="block-head">
        <span className="label">3 · Then make it stick</span>
        <h3 id="block-title">Random-target block</h3>
        <p>
          Pick three targets at the range: one left, one in the middle, one right. Hit these 10 balls in order, changing
          target and club every shot, like on the course. Go through your routine and say the drill&rsquo;s cue each time.
        </p>
        <p className="muted">
          Mixing shots like this helps a change last better than hitting the same shot 30 times, though the effect is
          small.
        </p>
        <button type="button" className="btn btn-small" onClick={() => setSeed((s) => (s * 16807 + 1) % 2 ** 31)}>
          New order
        </button>
      </div>
      <ol className="block-shots">
        {shots.map((s, i) => (
          <li key={i}>
            <b className="num">{i + 1}</b>
            <span>{s.target}</span>
            <span className="muted">{s.club}</span>
          </li>
        ))}
      </ol>
    </section>
  )
}

/** The free drill library, filterable by what you're working on. */
export function DrillsPage({ initialFault }: { initialFault: string | null }) {
  const [group, setGroup] = useState(
    () => GROUPS.find((g) => g.faults.includes(initialFault as Fault))?.id ?? "all",
  )
  const active = GROUPS.find((g) => g.id === group)!
  const drills = active.faults.length ? DRILLS.filter((d) => d.faults.some((f) => active.faults.includes(f))) : DRILLS

  return (
    <>
      <div className="page-head">
        <h1>Drills</h1>
        <p>
          {DRILLS.length} practice drills. Each has one cue to think about, a slow stage to feel it at home and a stage
          for the range. After you analyse a swing, SwingIQ points you to the ones for your biggest fault.
        </p>
      </div>
      <div className="chips" role="group" aria-label="Filter drills">
        {GROUPS.map((g) => (
          <button key={g.id} type="button" aria-pressed={g.id === group} onClick={() => setGroup(g.id)}>
            {g.label}
          </button>
        ))}
      </div>
      <div className="drill-grid">
        {drills.map((d) => (
          <DrillCard key={d.id} drill={d} />
        ))}
      </div>
      <RandomBlock />
    </>
  )
}
