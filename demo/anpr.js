/** The steps around the two networks, the same as in plate_reader.py. No browser objects here, so test_reader.py runs it in Node. */

export const CHARS = '-皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新ABCDEFGHJKLMNPQRSTUVWXYZ0123456789'
export const WIDTH = 192, HEIGHT = 96, MARGIN = 0.08, SIDE = 640, PLACES = 8

/** Which source pixels make one new pixel and how much each of them counts, in whole numbers as Pillow keeps them. */
function weights(size, from, to, out) {
  const scale = Math.fround(to - from) / out, wide = Math.max(scale, 1), list = []
  for (let i = 0; i < out; i++) {
    const centre = from + (i + 0.5) * scale
    const first = Math.max(0, Math.trunc(centre - wide + 0.5)), last = Math.min(size, Math.trunc(centre + wide + 0.5))
    const part = [], share = []
    for (let k = first; k < last; k++) part.push(Math.max(0, 1 - Math.abs((k - centre + 0.5) * (1 / wide))))
    const whole = 1 / part.reduce((a, b) => a + b, 0)
    for (const p of part) share.push(Math.trunc(p * whole * 4194304 + 0.5))
    list.push([first, share])
  }
  return list
}

/** Resizes the part `box` of an RGBA picture to RGB, exactly as Pillow's bilinear resize does it. */
export function resize({ data, width, height }, box, outWidth, outHeight) {
  const [x1, y1, x2, y2] = box.map(Math.fround)
  const across = weights(width, x1, x2, outWidth), down = weights(height, y1, y2, outHeight)
  const top = down[0][0], bottom = down[outHeight - 1][0] + down[outHeight - 1][1].length
  const half = new Uint8Array(outWidth * (bottom - top) * 3), out = new Uint8Array(outWidth * outHeight * 3)
  const round = v => Math.min(255, Math.floor((v + 2097152) / 4194304))
  for (let y = top, o = 0; y < bottom; y++) {
    for (const [first, share] of across) {
      let r = 0, g = 0, b = 0, at = (y * width + first) * 4
      for (const s of share) { r += data[at] * s; g += data[at + 1] * s; b += data[at + 2] * s; at += 4 }
      half[o++] = round(r); half[o++] = round(g); half[o++] = round(b)
    }
  }
  for (let y = 0, o = 0; y < outHeight; y++) {
    const [first, share] = down[y]
    for (let x = 0; x < outWidth * 3; x++) {
      let v = 0, at = (first - top) * outWidth * 3 + x
      for (const s of share) { v += half[at] * s; at += outWidth * 3 }
      out[o++] = round(v)
    }
  }
  return out
}

/** The box with a small margin, as the reader wants it: { pixels, box }, or null when the box has no area. */
export function cutPlate(picture, [x1, y1, x2, y2]) {
  const dx = (x2 - x1) * MARGIN, dy = (y2 - y1) * MARGIN
  const box = [Math.max(0, x1 - dx), Math.max(0, y1 - dy), Math.min(picture.width, x2 + dx), Math.min(picture.height, y2 + dy)]
  if (box[2] - box[0] < 1 || box[3] - box[1] < 1) return null
  return { pixels: resize(picture, box, WIDTH, HEIGHT), box }
}

/** { text, sure } from 8 x 66 probabilities. The eighth number of a blue plate says how sure it is that there is no eighth character. */
export function decode(probabilities) {
  let text = ''
  const sure = [], n = CHARS.length
  for (let place = 0; place < PLACES; place++) {
    let best = 0
    for (let c = 1; c < n; c++) if (probabilities[place * n + c] > probabilities[place * n + best]) best = c
    text += CHARS[best]
    sure.push(probabilities[place * n + best])
  }
  return { text: text.replace(/-+$/, ''), sure }
}

/** The vote of all readings: every character weighs as much as its reading was sure. `places` lists the candidates, best first. */
export function vote(readings) {
  const places = []
  for (let place = 0; place < PLACES; place++) {
    const weight = new Map()
    for (const { text, sure } of readings) {
      const char = text[place] ?? '-'
      weight.set(char, (weight.get(char) ?? 0) + sure[place])
    }
    const sum = [...weight.values()].reduce((a, b) => a + b, 0) || 1
    places.push([...weight].map(([char, w]) => ({ char, share: w / sum })).sort((a, b) => b.share - a.share))
  }
  return { text: places.map(p => p[0]?.char ?? '-').join('').replace(/-+$/, ''), places }
}

/** The picture as the detector wants it: the long side is 640, both sides are a multiple of 32, grey fills the rest. */
export function forDetector(picture) {
  const scale = SIDE / Math.max(picture.width, picture.height)
  const w = Math.round(picture.width * scale), h = Math.round(picture.height * scale)
  const width = Math.ceil(w / 32) * 32, height = Math.ceil(h / 32) * 32, left = (width - w) >> 1, top = (height - h) >> 1
  const small = resize(picture, [0, 0, picture.width, picture.height], w, h), n = width * height
  const input = new Float32Array(3 * n).fill(114 / 255)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) input[c * n + (y + top) * width + x + left] = small[(y * w + x) * 3 + c] / 255
  return { input, width, height, left, top, scale }
}

export function overlap(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1])
  if (w <= 0 || h <= 0) return 0
  return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
}

/** Boxes on the picture, the surest first, from the 5 x n numbers of the detector: centre, size and how sure it is. */
export function boxes(output, n, { left, top, scale }, { width, height }, least = 0.4) {
  const found = [], kept = []
  for (let i = 0; i < n; i++) {
    if (output[4 * n + i] < least) continue
    const [x, y, w, h] = [0, 1, 2, 3].map(k => output[k * n + i])
    const clip = (v, most) => Math.min(most, Math.max(0, v))
    found.push({ sure: output[4 * n + i], box: [clip((x - w / 2 - left) / scale, width), clip((y - h / 2 - top) / scale, height), clip((x + w / 2 - left) / scale, width), clip((y + h / 2 - top) / scale, height)] })
  }
  for (const f of found.sort((a, b) => b.sure - a.sure)) if (kept.every(k => overlap(k.box, f.box) < 0.5)) kept.push(f)
  return kept
}

/** The detector gets every picture 640 pixels long, so a small plate on a large photo is lost. Here the photo is cut into parts that are
 *  looked at one by one: 2 x 2, then 4 x 4, while a part still has 640 pixels of its own. Neighbours share a quarter, so that no plate is
 *  cut in both. Each part is [left, top, width, height]. */
export function closer(width, height) {
  const levels = []
  for (const n of [2, 4]) {
    const share = 1 / (n - (n - 1) * 0.25), w = Math.ceil(width * share), h = Math.ceil(height * share)
    if (Math.max(w, h) < SIDE) break
    const at = (i, all, part) => Math.round(i * (all - part) / (n - 1))
    levels.push(Array.from({ length: n * n }, (_, k) => [at(k % n, width, w), at(Math.floor(k / n), height, h), w, h]))
  }
  return levels
}

/** What was read in one part of the picture, moved to its place. A plate cut by an edge of the part is left to the neighbour that sees all of it. */
export function inPlace(plates, [left, top, w, h], { width, height }) {
  const whole = ([x1, y1, x2, y2]) => (x1 > 2 || !left) && (y1 > 2 || !top) && (x2 < w - 2 || left + w >= width) && (y2 < h - 2 || top + h >= height)
  const move = list => list.map((v, i) => v + (i % 2 ? top : left))
  return plates.filter(p => whole(p.box)).map(p => ({ ...p, box: move(p.box), corners: move(p.corners) }))
}

/** Two parts can see the same plate: the surer reading stays. What was found `before` stays as it is. */
export function once(plates, before = []) {
  const kept = [...before], least = p => Math.min(...p.sure)
  for (const p of [...plates].sort((a, b) => least(b) - least(a))) if (kept.every(k => overlap(k.box, p.box) < 0.3)) kept.push(p)
  return kept
}

/** Looks at the parts of a photo, one level of closer() after another, and adds to `before` what is new. Ends with the level that has found
 *  something, or goes through them `all`. `look(part, done, total)` gives the plates of a part, or nothing when the visitor has stopped it.
 *  `left` are the levels that were not looked at to the end. */
export async function partByPart(levels, before, all, look) {
  const total = levels.flat().length
  let plates = before, done = 0
  for (const [k, parts] of levels.entries()) {
    const found = []
    for (const part of parts) {
      const answer = await look(part, done++, total)
      if (!answer) return { plates: once(found, plates), left: levels.slice(k) }
      found.push(...answer)
    }
    plates = once(found, plates)
    if (!all && plates.length > before.length) return { plates, left: levels.slice(k + 1) }
  }
  return { plates, left: [] }
}

/** Does one job after another, also when the next one is asked for before the last has ended. */
export function inTurn(job) {
  let last = Promise.resolve()
  return what => last = last.then(() => job(what))
}

/** Keeps a few pictures around the current frame, so that steps are instant and memory stays small. One that did not come is asked for again. */
export function gallery(load, frames, ahead = 8) {
  const kept = new Map()
  const get = i => {
    if (!kept.has(i)) { kept.set(i, load(i)); kept.get(i).catch(() => kept.delete(i)) }
    return kept.get(i)
  }
  return i => {
    for (const k of kept.keys()) if (Math.abs(k - i) > 3 * ahead) kept.delete(k)
    const now = get(i)
    now.then(() => { for (let k = 1; k <= ahead; k++) if (i + k < frames) get(i + k) }, () => {})
    return now
  }
}

/** Keeps the number of a plate from frame to frame. Simpler than ByteTrack: a plate is expected where its last two
 *  boxes point to, and the closest new box takes its number. After `patience` frames without it the number is retired. */
export class Tracker {
  constructor(patience = 10) { this.patience = patience; this.tracks = []; this.next = 1 }

  update(list) {
    const pairs = [], ids = new Array(list.length)
    for (const t of this.tracks) {
      const guess = t.box.map((v, i) => v + (t.speed[i] ?? 0) * (t.missed + 1)), size = guess[2] - guess[0]
      list.forEach((box, i) => {
        const far = Math.hypot((box[0] + box[2] - guess[0] - guess[2]) / 2, (box[1] + box[3] - guess[1] - guess[3]) / 2) / Math.max(size, box[2] - box[0])
        const grown = (box[2] - box[0]) / size
        if (far < 1 && grown > 0.4 && grown < 2.5) pairs.push({ t, i, far })
      })
    }
    const used = new Set()
    for (const { t, i } of pairs.sort((a, b) => a.far - b.far)) {
      if (used.has(t) || ids[i]) continue
      used.add(t)
      t.speed = list[i].map((v, k) => (v - t.box[k]) / (t.missed + 1))
      t.box = list[i]; t.missed = 0; ids[i] = t.id
    }
    for (const t of this.tracks) if (!used.has(t)) t.missed++
    this.tracks = this.tracks.filter(t => t.missed <= this.patience)
    list.forEach((box, i) => { if (!ids[i]) this.tracks.push({ id: ids[i] = this.next++, box, speed: [], missed: 0 }) })
    return ids
  }
}
