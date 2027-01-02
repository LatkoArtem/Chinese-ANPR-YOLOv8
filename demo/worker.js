/** Runs the two networks away from the page, so that it never freezes. Pictures come in, plates go out, nothing is sent anywhere. */
import { CHARS, HEIGHT, PLACES, WIDTH, boxes, cutPlate, decode, forDetector, inTurn } from './anpr.js'

let ort, detector, reader, device = 'wasm'
const here = new URL('.', import.meta.url).href

async function download(name, tell) {
  const answer = await fetch(new URL(name, here))
  if (!answer.ok) throw new Error(`${name}: HTTP ${answer.status}`)
  const total = SIZES[name], parts = []
  let got = 0
  for (const stream = answer.body.getReader(); ;) {
    const { done, value } = await stream.read()
    if (done) break
    parts.push(value); got += value.length
    tell(Math.min(1, got / total), got)
  }
  const bytes = new Uint8Array(got)
  parts.reduce((at, p) => { bytes.set(p, at); return at + p.length }, 0)
  return bytes
}
const SIZES = { 'models/detector.onnx': 26e6, 'models/reader.onnx': 4e6 }

async function load(withDetector) {
  if (!ort) {
    const gpu = withDetector && await navigator.gpu?.requestAdapter().catch(() => null)
    if (gpu) device = 'webgpu'
    ort = await import(gpu ? './ort/ort.webgpu.min.mjs' : './ort/ort.wasm.min.mjs')
    ort.env.wasm.wasmPaths = here + 'ort/'
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
  }
  const tell = what => (share, bytes) => postMessage({ type: 'loading', what, share, bytes })
  reader ??= await ort.InferenceSession.create(await download('models/reader.onnx', tell('reader')), { logSeverityLevel: 3, executionProviders: ['wasm'] })
  if (withDetector && !detector) {
    const bytes = await download('models/detector.onnx', tell('detector'))
    postMessage({ type: 'loading', what: 'start', share: 1 })
    try { detector = await ort.InferenceSession.create(bytes, { logSeverityLevel: 3, executionProviders: device === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'] }) }
    catch (error) {
      if (device === 'wasm') throw error
      device = 'wasm'  // the graphics card is there but cannot take this network
      detector = await ort.InferenceSession.create(bytes, { logSeverityLevel: 3, executionProviders: ['wasm'] })
    }
  }
}

async function detect(picture) {
  const ready = forDetector(picture)
  const { output0 } = await detector.run({ images: new ort.Tensor('float32', ready.input, [1, 3, ready.height, ready.width]) })
  return boxes(await output0.getData(), output0.dims[2], ready, picture)
}

async function read(picture, list) {
  const cuts = list.map(box => cutPlate(picture, box)), full = cuts.filter(Boolean)
  if (!full.length) return cuts
  const input = new Float32Array(full.length * HEIGHT * WIDTH * 3)
  full.forEach((cut, i) => input.set(cut.pixels, i * HEIGHT * WIDTH * 3))
  const { characters, corners } = await reader.run({ plates: new ort.Tensor('float32', input, [full.length, HEIGHT, WIDTH, 3]) })
  const size = PLACES * CHARS.length
  let i = 0
  return cuts.map(cut => {
    if (!cut) return null
    const [x1, y1, x2, y2] = cut.box, at = i++
    const points = [...corners.data.subarray(at * 8, at * 8 + 8)].map((v, k) => k % 2 ? y1 + v * (y2 - y1) : x1 + v * (x2 - x1))
    return { ...decode(characters.data.subarray(at * size, (at + 1) * size)), corners: points }
  })
}

// A new file may come while a picture of the old one is still being read, and two runs of a network at once wait for each other forever.
onmessage = inTurn(async ({ data }) => {
  try {
    await load(!data.boxes)
    const canvas = new OffscreenCanvas(data.picture.width, data.picture.height), pen = canvas.getContext('2d', { willReadFrequently: true })
    pen.drawImage(data.picture, 0, 0)
    data.picture.close()
    const picture = pen.getImageData(0, 0, canvas.width, canvas.height), began = performance.now()
    const found = data.boxes ? data.boxes.map(box => ({ box })) : await detect(picture), middle = performance.now()
    const texts = await read(picture, found.map(f => f.box))
    const plates = found.map((f, i) => ({ ...f, ...texts[i] })).filter(f => f.text)
    postMessage({ type: 'done', id: data.id, plates, device, detectMs: middle - began, readMs: performance.now() - middle })
  } catch (error) { postMessage({ type: 'failed', id: data.id, message: String(error?.message ?? error) }) }
})
