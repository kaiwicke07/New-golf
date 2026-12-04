# SwingIQ

Free golf swing analysis that runs entirely in your browser. Upload or record a video of your swing; SwingIQ tracks your body frame by frame, finds the four key moments (address, top, impact, finish), measures your swing, tells you the one thing to fix first, and gives you drills to fix it.

**Private by design:** the video is analysed on your device with MediaPipe pose tracking. Nothing is uploaded, there's no account, and no AI service is involved.

## What it measures

| Check | Camera view | What it means | Trust |
|---|---|---|---|
| Tempo | both | Backswing time over downswing time, timed from the hands, with a ± from the frame rate | measured, or rough when the ± is wide |
| Head height | both | Rising or dipping between address and impact | measured |
| Lead arm | face-on | Elbow angle as the hands pass shoulder height; only a big bend is flagged | rough |
| Head movement | face-on | Head sliding toward the target by impact | measured |
| Hip sway | face-on | Hips sliding away from the target in the backswing | measured |
| Shoulder turn | face-on | A band (short, half, full) from how much the shoulders narrow on camera; never the main fix | rough |
| Finish over lead foot | face-on | Hips stacked over the lead foot (video can't see pressure) | measured |
| Posture at address | down the line | Forward bend from the hips | estimate (±10°) |
| Posture kept | down the line | Standing up through impact (early extension) | estimate (±10°) |
| Hips toward the ball | down the line | Hips moving toward the ball by impact | measured |
| Knee flex | down the line | Trail knee bend at address; the hidden lead knee is shown as rough | estimate (±10°) |

Each check has a target range; anything outside it maps to drills in a 14-drill library, ordered so setup problems come before movement, rhythm and finish. One 2D camera can't see everything, so each reading says how far to trust it: *measured* (movement in the camera's plane), *estimate* (an angle, about ±10°) or *rough* (out of plane or a hidden joint). A rough reading can be the priority fix only when it's far off, and shoulder turn never can. The address and finish markers are the hardest to find automatically, so you can move them a frame at a time and the measurements update.

## How it works

1. **Pose tracking** (`src/pose/detect.ts`): MediaPipe's pose landmarker (full model, served from this site) runs on each sampled frame, up to 240 frames per clip, on the GPU when available.
2. **Cleaning** (`src/analysis/series.ts`): low-confidence landmarks, and a wrist that jumps off the club (both hands hold it, so the wrists can't be far apart), are interpolated, then smoothed with a short centred moving average.
3. **Phases** (`src/analysis/phases.ts`): impact is near the fastest hand speed; address is the last still moment with the hands low before that; the top is the highest the hands go in between; the finish is the highest after impact. Stillness is relative to the clip's peak speed, so slow-motion video works.
4. **Measurements** (`src/analysis/metrics.ts`): angles and distances normalised by the golfer's own torso length or shoulder width, so camera distance doesn't matter.
5. **Coaching** (`src/coach/`): a priority order picks the first fault to fix; drills are written out step by step.

History is kept in the browser's local storage.

## Development

```bash
npm install      # also copies MediaPipe's wasm into public/mediapipe
npm run dev
npm test         # includes two real swings from the sample clip as fixtures
npm run build
```

## Credits

- Pose tracking: [MediaPipe](https://developers.google.com/mediapipe) (Apache 2.0)
- Sample clip: "Suvichaya Vinijchaitham Golf Swing Slow Mo 2026" by Hut2026, CC0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Suvichaya_Vinijchaitham_Golf_Swing_Slow_Mo_2026.webm)
