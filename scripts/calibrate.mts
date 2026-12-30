// Scores labelled essays with the real pipeline and prints the calibration.
// Usage: node scripts/calibrate.mts <folder of {"document": ...}[] JSON files>
// Files with "_real_" in the name are human, "gpt3" or "modern" are AI. The rest are
// AI-edited human text and are only reported.
import fs from 'node:fs'
import path from 'node:path'
import { rawScores } from '../lib/detector.ts'
import { cleanText } from '../lib/text.ts'

const dir = process.argv[2]
const only = process.argv[3]
const sets: Record<string, number[]> = {}
for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.json') && (!only || new RegExp(only).test(f)))) {
  const docs = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'))
  sets[file.replace('.json', '')] = []
  for (const d of docs) sets[file.replace('.json', '')].push((await rawScores(cleanText(d.document).text)).raw)
}
if (only) {
  console.log(JSON.stringify(sets))
  process.exit()
}

const human = Object.keys(sets).filter((k) => /_real_/.test(k)).flatMap((k) => sets[k])
const ai = Object.keys(sets).filter((k) => /gpt3|modern/.test(k)).flatMap((k) => sets[k])
let wins = 0
for (const h of human) for (const a of ai) wins += a > h ? 1 : a === h ? 0.5 : 0
console.log('AUROC', (wins / human.length / ai.length).toFixed(3))

// Logistic fit with both classes weighted equally.
let slope = 1
let bias = 0
for (let step = 0; step < 100_000; step++) {
  let gs = 0
  let gb = 0
  for (const [xs, y] of [[human, 0], [ai, 1]] as [number[], number][]) {
    for (const x of xs) {
      const error = 1 / (1 + Math.exp(-(slope * x + bias))) - y
      gs += (error * x) / xs.length
      gb += error / xs.length
    }
  }
  slope -= 0.05 * gs
  bias -= 0.05 * gb
}
const p = (x: number) => 1 / (1 + Math.exp(-(slope * x + bias)))
console.log('SLOPE', slope.toFixed(3), 'CENTER', (-bias / slope).toFixed(3))
for (const fpr of [0.02, 0.05, 0.1]) {
  const cut = human.toSorted((a, b) => b - a)[Math.floor(fpr * human.length)]
  console.log(`\nAI_AT ${p(cut).toFixed(3)} flags ${fpr * 100}% of human texts`)
  for (const [name, xs] of Object.entries(sets))
    console.log(`  ${name}: ${((100 * xs.filter((x) => x > cut).length) / xs.length).toFixed(0)}%`)
}
