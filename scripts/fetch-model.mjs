// Downloads the detector weights at a pinned revision and checks every hash.
// Copies live in .next/cache too, which Vercel keeps between builds, so a build still
// works if Hugging Face is down.
import { createHash } from 'node:crypto'
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import path from 'node:path'

const A = 'https://huggingface.co/Deckard618/textdet/resolve/8b677e1bd3bc6421ae710352cda13ca65502147b/ettin-68m'
const B = 'https://huggingface.co/limanup/e5-small/resolve/56bbff3ca7e006e02dbff3f98c7c9f29fabeb4b5'
const FILES = [
  ['a/model.onnx', `${A}/model.onnx`, 'd720129864ed3ecb7be5de85acf33d2fd62e5d4f8351de0e4cd1310de03adfe7'],
  ['a/tokenizer.json', `${A}/tokenizer.json`, 'c24b1448c7b6762d0e4bf1c0b7b1e74a360039228f9ecf5a96a5fc789c07f49b'],
  ['a/tokenizer_config.json', `${A}/tokenizer_config.json`, 'ae259bc5a759227111e5401566f666b000d430048c6bade7317bb25fcce6204a'],
  ['b/model.onnx', `${B}/onnx/model_quantized.onnx`, '82c69a2c2c72c333be87b78269ccc557592e9e9c5982c599330d1f735cfb50e6'],
  ['b/tokenizer.json', `${B}/tokenizer.json`, 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'],
  ['b/tokenizer_config.json', `${B}/tokenizer_config.json`, '877f642f7c9ac35cb68734fe3bafbb238c90afd3e91ffc27951a26cc49b0d297'],
]

const matches = async (file, hash) => {
  try {
    return createHash('sha256').update(await readFile(file)).digest('hex') === hash
  } catch {
    return false
  }
}

async function download(url, file) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(url)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      return await writeFile(file, Buffer.from(await response.arrayBuffer()))
    } catch (error) {
      if (attempt === 4) throw new Error(`Could not download ${url}: ${error.message}`)
      await new Promise((r) => setTimeout(r, attempt * 2000))
    }
  }
}

await Promise.all(
  FILES.map(async ([name, url, hash]) => {
    const file = path.join('model', name)
    const cached = path.join('.next/cache/model', name)
    await mkdir(path.dirname(file), { recursive: true })
    await mkdir(path.dirname(cached), { recursive: true })
    if (!(await matches(file, hash))) {
      if (await matches(cached, hash)) await copyFile(cached, file)
      else await download(url, file)
      if (!(await matches(file, hash))) throw new Error(`${name} does not match its expected hash`)
    }
    if (!(await matches(cached, hash))) await copyFile(file, cached)
  }),
)
// On Linux, onnxruntime's installer also downloads GPU libraries. They would push the
// function past Vercel's 250 MB limit, and there is no GPU to use them.
if (process.env.VERCEL) {
  const dir = 'node_modules/onnxruntime-node/bin/napi-v6/linux/x64'
  for (const file of await readdir(dir)) {
    if (!file.includes('_providers_')) continue
    console.log(`Removing ${file} (${Math.round((await stat(path.join(dir, file))).size / 1e6)} MB)`)
    await rm(path.join(dir, file))
  }
}
console.log('Detector model ready')
