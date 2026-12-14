// מריץ את הקוד המקורי של הנגן Kauto על קובץ PCM (float32, 16kHz מונו) ומדפיס JSON.
// שימוש: KAUTO=/path/to/kauto-music-player npx tsx tests/kauto_ref.mts file.f32
import fs from 'node:fs'
import path from 'node:path'

const root = process.env.KAUTO
if (!root) throw new Error('KAUTO env var must point to a kauto-music-player checkout')
const core = await import(path.join(root, 'electron/rec/core.ts'))
const live = await import(path.join(root, 'electron/rec/live.ts'))
const b = fs.readFileSync(process.argv[2])
const s = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)
const starts = core.patchStarts(core.frameCount(s.length), 40)
console.log(JSON.stringify({
  starts,
  harm: Array.from(core.harmonyProfile(s, starts) || []),
  live: Array.from(live.liveFeatures(s) || []),
}))
