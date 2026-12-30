import path from 'node:path'
import { readFile } from 'node:fs/promises'
import * as ort from 'onnxruntime-node'
import { Tokenizer } from '@huggingface/tokenizers'
import { splitSentences } from './text.ts'

// Two small open detectors (both MIT) read each passage and their scores are blended.
// They were trained differently, so together they wrongly flag fewer human essays than
// either does alone. Numbers are in README.md, "How accurate is it".

export type Verdict = 'human' | 'unclear' | 'ai'

export interface Passage {
  start: number
  end: number
  words: number
  score: number // 0..1
  verdict: Verdict
}

export interface Detection {
  score: number
  verdict: Verdict
  passages: Passage[]
}

// Set by scripts/calibrate.mts. See README before changing.
const SLOPE = 1.372
const CENTER = 1.281
const AI_AT = 0.779 // 5% of human test texts score above this
const HUMAN_BELOW = 0.5

const MAX_TOKENS = 512
const PASSAGE_WORDS = 180
const TAIL_WORDS = 70

interface Model {
  session: ort.InferenceSession
  tokenizer: Tokenizer
}

async function load(name: 'a' | 'b'): Promise<Model> {
  const dir = path.join(process.cwd(), 'model', name)
  const json = async (file: string) => JSON.parse(await readFile(path.join(dir, file), 'utf8'))
  const [session, tokenizer, config] = await Promise.all([
    ort.InferenceSession.create(path.join(dir, 'model.onnx'), {
      intraOpNumThreads: 2,
      // Idle threads would otherwise burn billed CPU time.
      extra: { session: { intra_op: { allow_spinning: '0' } } },
    }),
    json('tokenizer.json'),
    json('tokenizer_config.json'),
  ])
  return { session, tokenizer: new Tokenizer(tokenizer, config) }
}

let models: Promise<[Model, Model]> | undefined
function getModels() {
  models ??= Promise.all([load('a'), load('b')]).catch((error) => {
    models = undefined // let the next request try again
    throw error
  })
  return models
}

async function margin({ session, tokenizer }: Model, text: string): Promise<number> {
  let ids = tokenizer.encode(text).ids
  if (ids.length > MAX_TOKENS) ids = [...ids.slice(0, MAX_TOKENS - 1), ids[ids.length - 1]]
  const shape = [1, ids.length]
  const output = await session.run(
    {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), shape),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape),
    },
    ['logits'],
  )
  const logits = output.logits.data as Float32Array
  return logits[1] - logits[0] // index 0 is human, index 1 is AI, in both models
}

export function splitPassages(text: string) {
  const passages: { start: number; end: number; words: number }[] = []
  for (const s of splitSentences(text)) {
    const last = passages.at(-1)
    if (last && last.words + s.words <= PASSAGE_WORDS) {
      last.end = s.end
      last.words += s.words
    } else passages.push({ ...s })
  }
  // A short tail is too little to judge alone, so it joins the passage before it.
  const tail = passages.at(-1)
  if (passages.length > 1 && tail && tail.words < TAIL_WORDS) {
    passages.pop()
    const last = passages[passages.length - 1]
    last.end = tail.end
    last.words += tail.words
  }
  return passages
}

export async function rawScores(text: string) {
  const [a, b] = await getModels()
  const scored = []
  for (const p of splitPassages(text)) {
    const slice = text.slice(p.start, p.end)
    scored.push({ ...p, raw: (await margin(a, slice)) / 1.5 + (await margin(b, slice)) / 3 })
  }
  const words = scored.reduce((n, p) => n + p.words, 0)
  return { passages: scored, raw: scored.reduce((n, p) => n + p.raw * p.words, 0) / words }
}

const toScore = (raw: number) => 1 / (1 + Math.exp(-SLOPE * (raw - CENTER)))
const toVerdict = (score: number): Verdict =>
  score >= AI_AT ? 'ai' : score < HUMAN_BELOW ? 'human' : 'unclear'

export async function detect(text: string): Promise<Detection> {
  const { passages, raw } = await rawScores(text)
  const score = toScore(raw)
  return {
    score,
    verdict: toVerdict(score),
    passages: passages.map(({ raw: r, ...p }) => ({ ...p, score: toScore(r), verdict: toVerdict(toScore(r)) })),
  }
}
