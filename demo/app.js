import { closer, gallery, inPlace, partByPart, vote, Tracker } from './anpr.js'
import { TEXT, province } from './text.js'

const $ = id => document.getElementById(id)
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e }
const svg = (tag, attributes = {}, ...kids) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attributes) e.setAttribute(k, attributes[k]); e.append(...kids); return e }
const percent = share => `${Math.floor(share * 100 + 1e-6)}%`
const remember = (key, value) => { try { localStorage[key] = value } catch { /* private window */ } }
const recall = key => { try { return localStorage[key] } catch { return null } }

/* A session is one video, or one photo as a video of one frame:
   { size, fps, frames, picture(i), tracks: [{ id, drawn?, seen: [{ frame, box, corners, text, sure, old?, oldVoted? }] }], frame, track }
   `lost`: the picture of this frame did not come. `left`: the parts of a photo that were not searched for smaller plates.
   `zoom` is how many pixels of the visitor's file one pixel of the picture stands for.
   While the visitor's own file waits for the networks its `frames` is 0: there is a picture, but nothing is read yet. */
let example, own, tab = 'example', lang = 'en', t = TEXT.en, playing = null
const session = () => tab === 'own' ? own : example

const votes = track => { for (track.votes ??= []; track.votes.length < track.seen.length;) track.votes.push(vote(track.seen.slice(0, track.votes.length + 1))); return track.votes }
/** The last look at the plate up to this frame: its place in `seen`, or -1 when the plate has not come yet. */
const lookAt = (track, frame) => track.seen.findLastIndex(s => s.frame <= frame)
/** How sure the least sure character is: by the votes of all frames so far, or on the only frame. A network is never completely sure. */
const least = (track, at) => Math.min(...votes(track)[at].places.map(p => p[0].share), at ? 1 : Math.min(0.99, ...track.seen[0].sure))
const wrongPlaces = (text, right) => [...right].reduce((n, c, i) => n + (text[i] !== c), 0) + Math.max(0, text.length - right.length)

/** A text with the wrong characters marked. */
function marked(text, right) {
  if (!right) return [text]
  return [...text].map((c, i) => c === right[i] ? c : el('span', { className: 'miss', textContent: c }))
}

// ------------------------------------------------------------------------------------------- the picture
// Kept in memory and not on the graphics card: reading pixels back from there stopped the page for a quarter of a second.
// Only the first getContext of a canvas can choose this.
for (const id of ['picture', 'cut', 'flat']) $(id).getContext('2d', { willReadFrequently: true })
let shown = 0
async function drawPicture(s) {
  const turn = ++shown, image = await s.picture(s.frame).catch(() => null)
  if (turn !== shown || s !== session()) return  // the visitor is already at another frame or tab
  s.lost = !image
  const canvas = $('picture')
  canvas.hidden = s.lost; $('marks').toggleAttribute('hidden', s.lost)
  if (s.lost) pause()
  if (s === example && s.lost !== !!notices.example) { notice('example', s.lost ? 'noPicture' : null, { actions: ['retry'] }) }
  if (image) {
    if (canvas.width !== s.size[0] || canvas.height !== s.size[1]) [canvas.width, canvas.height] = s.size
    canvas.getContext('2d').drawImage(image, 0, 0, ...s.size)
    drawMarks(s)
  }
  drawCuts(s)
}

function drawMarks(s) {
  const marks = $('marks'), [w, h] = s.size, frame = $('frame').getBoundingClientRect()
  marks.setAttribute('viewBox', `0 0 ${w} ${h}`)
  const unit = Math.max(w / frame.width, h / frame.height), size = 14 * unit
  const shapes = [], labels = [], taken = []
  // The picked plate comes last, so that no other label covers it.
  for (const track of [...s.tracks].sort((a, b) => (a === s.track) - (b === s.track))) {
    const at = lookAt(track, s.frame), look = track.seen[at]
    if (look?.frame !== s.frame) continue
    const text = votes(track)[at].text, points = look.corners.join(' '), wide = (text.length * 0.62 + 1.5) * size
    const ys = look.corners.filter((_, i) => i % 2), inside = x => Math.min(w - wide, Math.max(0, x)), tall = size * 1.6
    const above = Math.max(0, Math.min(...ys) - size * 1.9), under = Math.min(h - tall, Math.max(...ys) + size * 0.3), left = inside(look.box[0]), right = inside(look.box[2] - wide)
    // Close plates on a photo: a label that would cover another one moves. In a video it would jump from frame to frame.
    const places = [[left, above], [right, above], [left, under], [right, under]], free = ([x, y]) => !taken.some(l => Math.abs(l.y - y) < tall && x < l.x + l.wide && l.x < x + wide)
    const [x, y] = s.frames === 1 && places.find(free) || places[0]
    taken.push({ x, y, wide })
    const part = (...kids) => { const g = svg('g', { class: track === s.track ? 'picked' : '' }, ...kids); g.addEventListener('click', () => { s.track = track; draw() }); return g }
    shapes.push(part(svg('polygon', { points, class: 'halo' }), svg('polygon', { points })))
    labels.push(part(svg('rect', { x, y, width: wide, height: tall }), Object.assign(svg('text', { x: x + size * 0.5, y: y + size * 1.15, 'font-size': size }), { textContent: text })))
  }
  marks.replaceChildren(...shapes, ...labels)
}

/** The plate as the detector gives it, and seen from the front: every pixel of the flat picture is looked up on the frame. */
function drawCuts(s) {
  const at = s.track ? lookAt(s.track, s.frame) : -1, look = s.track?.seen[at], source = $('picture').getContext('2d')
  for (const id of ['cut', 'flat']) $(id).getContext('2d').clearRect(0, 0, 320, 104)
  if (s.lost || look?.frame !== s.frame) return
  const [w, h] = s.size, [x1, y1, x2, y2] = look.box, dx = (x2 - x1) * 0.06, dy = (y2 - y1) * 0.06
  const left = Math.max(0, Math.floor(x1 - dx)), top = Math.max(0, Math.floor(y1 - dy)), width = Math.min(w, Math.ceil(x2 + dx)) - left, height = Math.min(h, Math.ceil(y2 + dy)) - top
  if (width < 2 || height < 2) return
  const scale = Math.min(320 / width, 104 / height), pen = $('cut').getContext('2d')
  pen.imageSmoothingQuality = 'high'
  pen.drawImage($('picture'), left, top, width, height, (320 - width * scale) / 2, (104 - height * scale) / 2, width * scale, height * scale)
  const part = source.getImageData(left, top, width, height), flat = new ImageData(320, 104), at4 = (x, y, c) => part.data[(y * width + x) * 4 + c]
  const [ax, ay, bx, by, cx, cy, ex, ey] = look.corners.map((v, i) => v - (i % 2 ? top : left))
  const px = bx - cx, py = by - cy, qx = ex - cx, qy = ey - cy, sx = ax - bx + cx - ex, sy = ay - by + cy - ey, area = px * qy - py * qx
  const g = (sx * qy - sy * qx) / area, k = (px * sy - py * sx) / area
  for (let y = 0, o = 0; y < 104; y++) for (let x = 0; x < 320; x++) {
    const u = (x + 0.5) / 320 * 1.04 - 0.02, v = (y + 0.5) / 104 * 1.08 - 0.04, down = g * u + k * v + 1
    const fx = Math.min(width - 1.001, Math.max(0, ((bx - ax + g * bx) * u + (ex - ax + k * ex) * v + ax) / down - 0.5))
    const fy = Math.min(height - 1.001, Math.max(0, ((by - ay + g * by) * u + (ey - ay + k * ey) * v + ay) / down - 0.5))
    const ix = Math.floor(fx), iy = Math.floor(fy), mx = fx - ix, my = fy - iy
    for (let c = 0; c < 3; c++) flat.data[o++] = (at4(ix, iy, c) * (1 - mx) + at4(ix + 1, iy, c) * mx) * (1 - my) + (at4(ix, iy + 1, c) * (1 - mx) + at4(ix + 1, iy + 1, c) * mx) * my
    flat.data[o++] = 255
  }
  $('flat').getContext('2d').putImageData(flat, 0, 0)
}

// ------------------------------------------------------------------------------------------- the table of plates
/** One row of small marks: what kind each frame of the plate was. Equal neighbours are drawn as one. */
function strip(track, frames, kinds, y) {
  const out = []
  track.seen.forEach((s, i) => {
    const last = out.at(-1)
    if (last && last.kind === kinds[i] && last.to === s.frame) last.to++
    else out.push({ kind: kinds[i], from: s.frame, to: s.frame + 1 })
  })
  return out.map(r => svg('rect', { x: r.from, y, width: r.to - r.from, height: 8, class: `s-${r.kind}` }))
}

function buildTable(s) {
  $('tracks').tBodies[0].replaceChildren(...s.tracks.map(track => {
    const sure = track.seen.map(l => Math.min(...l.sure)), kind = p => p >= 0.9 ? 'sure' : p >= 0.6 ? 'half' : 'low'
    const lanes = track.drawn
      ? [...strip(track, s.frames, track.seen.map(l => l.text === track.drawn ? 'right' : 'wrong'), 0), ...strip(track, s.frames, track.seen.map(l => l.old === track.drawn ? 'right' : 'wrong'), 10)]
      : strip(track, s.frames, sure.map(kind), 5)
    const button = el('button', { type: 'button' }), row = el('tr', {},
      el('td', {}, button), el('td', { className: 'num' }),
      el('td', { className: 'strip-cell' }, el('div', { className: 'strip' }, svg('svg', { viewBox: `0 0 ${s.frames} 18`, preserveAspectRatio: 'none', 'aria-hidden': 'true' }, ...lanes), el('i'))),
      el('td', { className: s.recorded ? 'last old' : 'last' }))
    row.cells[3].dataset.name = s.recorded ? t.old : t.sure
    row.addEventListener('click', e => {
      const lane = e.target.closest('.strip')?.getBoundingClientRect()
      s.track = track
      if (lane) s.frame = Math.min(s.frames - 1, Math.floor((e.clientX - lane.left) / lane.width * s.frames))
      else if (track.seen[lookAt(track, s.frame)]?.frame !== s.frame) s.frame = track.seen.at(-1).frame < s.frame ? track.seen.at(-1).frame : track.seen[0].frame
      draw()
    })
    track.row = { row, button }
    return row
  }))
  const key = kind => svg('svg', { viewBox: '0 0 14 8', 'aria-hidden': 'true' }, svg('rect', { width: 14, height: 8, class: `s-${kind}` }))
  const note = (kind, text) => el('span', {}, key(kind), text)
  const smaller = el('button', { type: 'button', className: 'ghost', textContent: t.smaller })
  smaller.setAttribute('aria-describedby', 'not-searched')
  smaller.addEventListener('click', searchSmaller)
  $('legend').replaceChildren(...s.frames === 1 ? [el('span', { id: 'not-searched', textContent: t.notSearched }), smaller] : s.recorded ? [note('right', t.legendRight), note('wrong', t.legendWrong), el('span', { textContent: t.legendRows })]
    : [note('sure', t.legendSure), note('half', t.legendHalf), note('low', t.legendLow)])
  $('col-plate').textContent = s.frames === 1 ? t.colPlatePhoto : t.colPlate
  $('col-last').textContent = s.recorded ? t.colOld : t.colSure
  const n = s.frames, ticks = n > 3 ? [1, Math.round(n / 3), Math.round(2 * n / 3), n] : []
  $('ticks').replaceChildren(...ticks.map(k => Object.assign(el('span', { textContent: k }), { style: `left:${(k - 0.5) / n * 100}%` })))
}

function updateTable(s) {
  for (const track of s.tracks) {
    const at = lookAt(track, s.frame), { row, button } = track.row, sure = at < 0 ? 1 : least(track, at)
    button.replaceChildren(...at < 0 ? [el('span', { className: 'later', textContent: t.later(track.seen[0].frame + 1) })] : marked(votes(track)[at].text, track.drawn))
    button.setAttribute('aria-pressed', track === s.track)
    row.className = track === s.track ? 'picked' : ''
    row.cells[1].textContent = at + 1
    row.querySelector('.strip i').style.left = `${(s.frame + 0.5) / s.frames * 100}%`
    row.cells[3].replaceChildren(...at < 0 ? [] : track.drawn ? marked(track.seen[at].oldVoted, track.drawn)
      : sure < 0.6 ? [sign(false), el('b', { textContent: percent(sure) })] : [percent(sure)])
  }
}

// ------------------------------------------------------------------------------------------- the picked plate
const cell = (char, share, right, low = 0.6) => {
  const td = el('td', {}, el('b', {}, ...right ? marked1(char, right) : [char]))
  if (share !== undefined) td.append(el('span', { className: 'level' }, Object.assign(el('i', { className: share < low ? 'low' : '' }), { style: `width:${share * 100}%` })), el('small', { textContent: percent(share) }))
  return td
}
const marked1 = (char, right) => char ? marked(char, right) : [el('span', { className: 'miss', textContent: '–' })]
const sign = ok => svg('svg', { viewBox: '0 0 20 20', class: ok ? 'ok' : 'no', 'aria-hidden': 'true' }, svg('path', { d: ICON[ok ? 'ok' : 'no'] }))
const ICON = { ok: 'M10 1a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM8.7 13.6 5 9.9l1-1 2.7 2.7L14 6.300l1 1z', no: 'M10 1a9 9 0 1 0 0 18 9 9 0 0 0 0-18zm3.500 11.500-1 1L10 11l-2.500 2.500-1-1L9 10 6.500 7.500l1-1L10 9l2.500-2.500 1 1L11 10z' }

function updatePanel(s) {
  const track = s.track, at = track ? lookAt(track, s.frame) : -1, look = track?.seen[at]
  $('panel').hidden = !track
  if (!track) return
  const now = look?.frame === s.frame, wide = look && Math.round((look.box[2] - look.box[0]) * (s.zoom ?? 1)), voted = look && votes(track)[at]
  $('panel-title').textContent = t.plate(track.id, look ? province(voted.text[0], lang) : '')
  $('panel-sub').textContent = !look ? t.later(track.seen[0].frame + 1) : now ? s.frames === 1 ? t.onPhoto(wide) : t.onFrame(s.frame + 1, wide) : t.gone(s.frame + 1, look.frame + 1)
  $('cut').setAttribute('aria-label', now ? t.cutLabel(look.text) : '—')
  $('flat').setAttribute('aria-label', now ? t.flatLabel(look.text) : '—')
  $('copy').hidden = !look
  const body = $('places').tBodies[0], verdict = $('verdict')
  if (!look) { body.replaceChildren(); verdict.replaceChildren(); return }
  const right = track.drawn, n = Math.max(look.text.length, voted.text.length, right?.length ?? 0), places = [...Array(n).keys()]
  const head = (title, sub) => el('th', { scope: 'row' }, title, ...sub ? [el('small', { textContent: sub })] : [])
  // After the plate has left, the row shows its last frame and says which one.
  const title = now ? s.frames === 1 ? t.rowPhoto : t.rowFrame : t.rowGone(look.frame + 1)
  const rows = [
    el('tr', {}, head(title, t.rowFrameSub), ...places.map(i => cell(look.text[i] ?? '', Math.min(0.99, look.sure[i]), right?.[i]))),  // a network is never completely sure
    ...s.frames > 1 ? [el('tr', { className: 'won' }, head(t.rowVote(at + 1), t.rowVoteSub), ...places.map(i => cell(voted.text[i] ?? '', voted.places[i][0].share, right?.[i]))),
      // Always there, even empty, so that the rows below do not jump while the video plays.
      el('tr', { className: 'plain' }, head(t.rowNext), ...places.map(i => {
        const second = voted.places[i][1]?.share >= 0.005 ? voted.places[i][1] : null
        return el('td', {}, el('b', { textContent: second?.char ?? '' }), el('small', { textContent: second ? percent(second.share) : '\u00a0' }))
      }))] : [],
  ]
  if (right) rows.push(el('tr', { className: 'plain' }, head(t.rowOld, title.toLowerCase()), ...places.map(i => el('td', {}, el('b', {}, ...marked1(look.old[i], right[i]))))),
    el('tr', { className: 'plain' }, head(t.rowDrawn, t.rowDrawnSub), ...places.map(i => cell(right[i]))))
  $('places').style.setProperty('--n', n)
  body.replaceChildren(...rows)
  const say = (ok, text) => el('p', {}, sign(ok), el('span', { textContent: text }))
  if (right) {
    const bad = wrongPlaces(voted.text, right), slip = now && wrongPlaces(look.text, right), moved = look.old !== right && look.old.slice(1, -1) === right.slice(2)
    verdict.replaceChildren(say(!bad, bad ? t.wrong(bad) : slip ? t.slip(slip) : t.right), ...now ? [say(look.old === right, look.old === right ? t.oldRight : moved ? t.oldMoved : t.oldWrong)] : [])
  } else {
    const sure = least(track, at), photo = s.frames === 1
    verdict.replaceChildren(say(sure >= 0.6, sure >= 0.6 ? (photo ? t.surePhoto : t.sureVote)(percent(sure)) : photo ? t.unsurePhoto : t.unsure))
  }
}

/** Puts a text on the clipboard and says so on the button for a moment. */
function copy(button, text) {
  const say = key => { $('copied').textContent = t[key]; button.classList.toggle('done', key === 'copied'); if (button.id === 'copy') button.title = t[key]; else button.textContent = t[key] }
  Promise.resolve(navigator.clipboard?.writeText(text) ?? Promise.reject()).then(() => say('copied'), () => say('notCopied'))
  clearTimeout(button.later)
  button.later = setTimeout(() => { $('copied').textContent = ''; button.classList.remove('done'); button.id === 'copy' ? button.title = t.copy : button.textContent = t.copyAll }, 1600)
}

// ------------------------------------------------------------------------------------------- all together
let networksReady = false
function draw() {
  const s = session(), blank = !s || s.lost, waiting = tab === 'example' && !s && !notices.example
  $('transport').hidden = tab === 'own' && (s?.frames ?? 0) < 2; $('tracks').closest('.tracks').hidden = !s?.tracks.length; $('drop').hidden = !!s || tab !== 'own'
  // The column of the panel is kept free while a file is being read, so that the picture does not move when the first plate comes.
  for (const [name, on] of Object.entries({ empty: tab === 'own' && !s?.track && !(s && work), photo: s?.frames === 1, own: tab === 'own' })) $('viewer').classList.toggle(name, on)
  $('panel').hidden = !s?.track; $('marks').toggleAttribute('hidden', blank); $('picture').hidden = blank; $('waiting').hidden = !waiting
  for (const id of ['back', 'play', 'next', 'seek']) $(id).disabled = !s
  if (!s || tab === 'accuracy') return
  $('frame').style.setProperty('--ratio', s.size[0] / s.size[1])
  if ($('tracks').shown !== s || s.changed) { buildTable(s); $('tracks').shown = s; s.changed = false }
  const seek = $('seek')
  seek.max = s.frames - 1; seek.value = s.frame; seek.style.setProperty('--at', `${s.frame / (s.frames - 1) * 100}%`)
  $('where').textContent = `${s.frame + 1} / ${s.frames}`
  seek.setAttribute('aria-valuetext', t.where(s.frame + 1, s.frames))
  $('back').disabled = s.frame === 0; $('next').disabled = s.frame === s.frames - 1
  $('live').hidden = !s.recorded; $('another').hidden = s.recorded; $('copy-all').hidden = s.recorded || s.tracks.length < 2
  $('live').textContent = networksReady ? t.live : t.liveFirst
  $('recorded').textContent = s.recorded ? t.recorded : s.time ? t.ownNote(...s.time, s.frames === 1) : ''
  const on = s.tracks.filter(k => k.seen[lookAt(k, s.frame)]?.frame === s.frame)
  $('picture').setAttribute('aria-label', t.picture(s.frame + 1, on.map(k => votes(k)[lookAt(k, s.frame)].text)))
  $('legend').hidden = s.frames === 1 && (!!work || !s.left.length)
  updateTable(s); updatePanel(s); drawPicture(s)
}

/** One message for a tab: what happened, and the buttons that help. Kept by its name, so that it follows the language. */
const notices = {}, ACTIONS = { another: () => $('file').click(), again: () => read(lastFile), retry: () => tab === 'own' ? read(lastFile) : tab === 'accuracy' ? openAccuracy() : example ? (notice('example', null), draw()) : openExample() }
function notice(where, key, { calm = false, actions = [], args = [] } = {}) { notices[where] = key && { key, calm, actions, args }; drawNotice(); if (key && where === tab) $('notice').scrollIntoView({ block: 'nearest' }) }
function drawNotice() {
  const n = notices[tab], box = $('notice')
  box.hidden = !n
  if (!n) { $('notice-text').textContent = ''; return }
  const text = typeof t[n.key] === 'function' ? t[n.key](...n.args) : t[n.key]
  box.classList.toggle('calm', n.calm)
  if ($('notice-text').textContent !== text) $('notice-text').textContent = text
  $('notice-actions').replaceChildren(...n.actions.map(name => { const b = el('button', { type: 'button', className: 'ghost', textContent: t[name] }); b.addEventListener('click', ACTIONS[name]); return b }))
}

/** When the picked plate has left, the panel goes on with one that is on the frame. */
function follow(s) {
  const on = s.tracks.filter(k => k.seen[lookAt(k, s.frame)]?.frame === s.frame)
  if (on.length && !on.includes(s.track)) s.track = on[0]
}
function go(frame) { const s = session(); if (!s) return; s.frame = Math.min(s.frames - 1, Math.max(0, frame)); follow(s); draw() }
function pause() { clearInterval(playing); playing = null; $('transport').classList.remove('playing'); $('play').setAttribute('aria-label', t.play); $('play').title = t.play }
function play() {
  const s = session()
  if (playing) return pause()
  if (s.frame === s.frames - 1) s.frame = 0
  $('transport').classList.add('playing'); $('play').setAttribute('aria-label', t.pause); $('play').title = t.pause
  playing = setInterval(() => session().frame < session().frames - 1 ? go(session().frame + 1) : pause(), 1000 / Math.min(12, s.fps))
}

const TABS = ['example', 'own', 'accuracy'], tabOf = hash => TABS.includes(hash.slice(1)) ? hash.slice(1) : 'example'
/** `past`: the browser's own "back" has already changed the address. */
function show(name, { focus = false, past = false } = {}) {
  pause()
  if (name !== tab) {
    if (!past) history.pushState(null, '', name === 'example' ? location.pathname + location.search : `#${name}`)
    scrollTo(0, 0)
  }
  tab = name
  for (const b of document.querySelectorAll('[data-tab]')) { const on = b.dataset.tab === tab; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; if (on && focus) b.focus() }
  $('viewer').hidden = tab === 'accuracy'; $('accuracy').hidden = tab !== 'accuracy'
  $('viewer').setAttribute('aria-labelledby', `tab-${tab === 'own' ? 'own' : 'example'}`)
  $('busy').hidden = tab !== 'own' || !work || work.stopped
  drawNotice()
  if (tab === 'accuracy') openAccuracy()
  draw()
}

async function openAccuracy() {
  notice('accuracy', null)
  const root = $('accuracy')
  if (!root.childElementCount) root.replaceChildren(el('p', { textContent: t.loadingAccuracy }))
  try { await (await import('./accuracy.js')).show(root, lang) } catch { root.replaceChildren(); notice('accuracy', 'noAccuracy', { actions: ['retry'] }) }
}

function speak(code) {
  lang = code; t = TEXT[lang]
  document.documentElement.lang = lang; document.title = t.page
  for (const e of document.querySelectorAll('[data-t]')) e.textContent = t[e.dataset.t]
  for (const e of document.querySelectorAll('[data-label]')) { e.setAttribute('aria-label', t[e.dataset.label]); if (/BUTTON|^A$/.test(e.tagName)) e.title = t[e.dataset.label] }
  $('facts').replaceChildren(...t.facts.map(([what, how]) => el('div', {}, el('dt', { textContent: what }), el('dd', { textContent: how }))))
  for (const b of document.querySelectorAll('[data-lang]')) b.setAttribute('aria-pressed', b.dataset.lang === lang)
  for (const s of [example, own]) if (s) s.changed = true
}

// ------------------------------------------------------------------------------------------- the example
const image = url => { const i = new Image(); i.src = url; return i.decode().then(() => i) }
const frameOfExample = i => `example/${String(i).padStart(3, '0')}.webp`
/** Opens where the vote is needed: on frame 35 the network takes the first character of plate 2 for another one. */
async function loadExample() {
  const data = await (await fetch('example/example.json')).json()
  const s = { ...data, recorded: true, frame: 34, picture: gallery(i => image(frameOfExample(i)), data.frames) }
  s.tracks = data.tracks.map(k => ({ ...k, seen: k.seen.map(([frame, box, corners, text, sure, old, oldVoted]) => ({ frame, box, corners, text, sure, old, oldVoted })) }))
  s.track = s.tracks[1]
  return s
}
async function openExample() {
  notice('example', null); if (tab === 'example') draw()
  try { example = await loadExample() } catch { notice('example', 'noExample', { actions: ['retry'] }) }
  if (tab === 'example') draw()
}

// ------------------------------------------------------------------------------------------- the visitor's own file
let worker, work = null, calls = 0, lastFile
function ask(picture, tell) {
  if (!worker) worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
  const id = ++calls
  return new Promise((done, fail) => {
    worker.onerror = e => fail(new Error(e.message || 'worker'))
    worker.onmessage = ({ data }) => {
      if (data.type === 'loading') tell(data)
      else if (data.id === id) data.type === 'done' ? done(data) : fail(new Error(data.message))
    }
    worker.postMessage({ id, picture }, [picture])
  })
}

/** A stopped reading may still get news from the worker, they must not open the progress again. */
function busy(text, share) {
  if (!work || work.stopped) return
  $('busy-text').textContent = text; $('busy-bar').style.width = `${share * 100}%`; $('busy').hidden = tab !== 'own'
}
/** The reader, 4 MB, comes first and the detector, 26 MB, after it. */
function tell({ what, share }) { const mb = what === 'reader' ? share * 4 : 4 + share * 26; busy(what === 'start' ? t.starting : t.loading(Math.round(mb)), mb / 30) }

/** The frames of a file, one after another: a photo is one frame, a video gives eight a second, at most fifteen seconds of it. */
async function* framesOf(file) {
  const fit = (w, h, most) => { const k = Math.min(1, most / Math.max(w, h)); return [Math.round(w * k), Math.round(h * k)] }
  if (!file.type.startsWith('video/')) {
    const picture = await createImageBitmap(file)
    yield { size: fit(picture.width, picture.height, 3200), full: picture.width, fps: 1, count: 1, source: picture }  // large, because small plates are searched on it part by part
    return
  }
  const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto', src: URL.createObjectURL(file) })
  try {
    await new Promise((ok, no) => { video.onloadeddata = ok; video.onerror = () => no(new Error('video')) })
    const fps = 8, count = Math.max(1, Math.floor(Math.min(15, video.duration || 0) * fps)), size = fit(video.videoWidth, video.videoHeight, 1600)
    for (let i = 0; i < count; i++) {
      await new Promise((ok, no) => { video.onseeked = ok; video.onerror = () => no(new Error('video')); video.currentTime = (i + 0.5) / fps })
      yield { size, full: video.videoWidth, fps, count, source: video }
    }
  } finally { URL.revokeObjectURL(video.src) }
}

/** The plates of one frame. On a photo where nothing is seen at once the parts of it are searched, smaller and smaller. */
async function platesOn(canvas, photo, mine) {
  const first = await ask(await createImageBitmap(canvas), tell), left = photo ? closer(canvas.width, canvas.height) : []
  networksReady = true
  return { ...first, left, ...first.plates.length || !left.length ? {} : await search(canvas, left, [], false, first, mine) }
}

/** Searches the parts of a photo. `time` is how long the networks have worked on it, and how long is still left is told by the parts already seen. */
async function search(canvas, levels, before, all, time, mine) {
  const began = performance.now(), { detectMs, readMs } = time, sum = { detectMs, readMs }
  const answer = await partByPart(levels, before, all, async (part, done, total) => {
    if (mine.stopped) return
    busy(t.closer(done + 1, total, done && (performance.now() - began) / done * (total - done) / 1000), done / total)
    const seen = await ask(await createImageBitmap(canvas, ...part), tell)
    sum.detectMs += seen.detectMs; sum.readMs += seen.readMs
    return inPlace(seen.plates, part, canvas)
  })
  return { ...answer, ...sum }
}

/** Where some plates were seen at once, the parts of the photo were not searched. This does it, and what was read already stays. */
async function searchSmaller() {
  const s = own, mine = work = { stopped: false }, before = s.tracks.map(k => k.seen[0])
  notice('own', null); draw(); busy(t.reading(1, 1), 0); $('busy').scrollIntoView({ block: 'nearest' }); $('stop').focus({ preventScroll: true })
  try {
    const { plates, left, detectMs, readMs } = await search(await s.picture(0), s.left, before, true, { detectMs: s.time[0], readMs: s.time[1] }, mine)
    if (work !== mine) return
    const fresh = plates.slice(before.length).map((p, i) => ({ id: before.length + i + 1, seen: [{ ...p, frame: 0 }] }))
    s.tracks.push(...fresh)
    Object.assign(s, { left, changed: true, track: fresh[0] ?? s.track, time: [Math.round(detectMs), Math.round(readMs), s.time[2]] })
    if (fresh.length || !mine.stopped) notice('own', 'searched', { calm: true, args: [fresh.length] })
  } catch (error) { trouble(error, true, mine) }
  finish(mine)
  // The button that was pressed is gone, and so is "Stop": the keyboard goes on from the picked plate.
  if (tab === 'own' && own === s && [document.body, $('stop')].includes(document.activeElement)) s.track.row.button.focus({ preventScroll: true })
}

/** What went wrong with the visitor's file, and how to go on. */
function trouble(error, opened, mine) {
  if (work !== mine) return
  const network = /HTTP|fetch|load|worker/i.test(error.message)
  if (network) { worker?.terminate(); worker = null }  // the next try starts afresh
  if (!own?.frames) own = null
  notice('own', network ? 'noNetwork' : opened ? 'failed' : 'noFile', { args: [error.message], actions: network || opened ? ['retry'] : [] })
}
function finish(mine) { if (work === mine) { work = null; $('busy').hidden = true; if (tab === 'own') draw() } }

/** Reads a file, or an address of a picture of the example. */
async function read(file) {
  if (work) work.stopped = true
  for (const url of own?.urls ?? []) URL.revokeObjectURL(url)
  const mine = work = { stopped: false }, tracker = new Tracker(), byId = new Map(), urls = []
  own = null; lastFile = file; notice('own', null); show('own'); scrollTo(0, 0); busy(t.reading(1, 1), 0)
  const canvas = document.createElement('canvas'), pen = canvas.getContext('2d')
  let i = 0, total = 0, opened = false, detect = 0, reading = 0
  try {
    for await (const { size, full, fps, count, source } of framesOf(typeof file === 'string' ? await (await fetch(file)).blob() : file)) {
      if (mine.stopped) break
      opened = true; total = count;
      [canvas.width, canvas.height] = size
      pen.drawImage(source, 0, 0, ...size)
      // The picture is on the screen at once, the networks may still be on their way.
      if (!i) { own = { size, zoom: full / size[0], fps, frames: 0, frame: 0, tracks: [], urls, picture: async () => canvas }; if (tab === 'own') draw() }
      const blob = count > 1 && new Promise(ok => canvas.toBlob(ok, 'image/jpeg', 0.9))
      busy(t.reading(i + 1, count), i / count)
      const answer = await platesOn(canvas, count === 1, mine)
      if (work !== mine) return
      if (mine.stopped && count === 1) break
      if (blob) urls.push(URL.createObjectURL(await blob))
      const ids = tracker.update(answer.plates.map(p => p.box))
      answer.plates.forEach((p, k) => {
        if (!byId.has(ids[k])) { const track = { id: byId.size + 1, seen: [] }; byId.set(ids[k], track); own.tracks.push(track) }
        byId.get(ids[k]).seen.push({ frame: i, box: p.box, corners: p.corners, text: p.text, sure: p.sure })
      })
      if (i || count === 1) { detect += answer.detectMs; reading += answer.readMs }  // the first frame also warms the networks up
      const n = Math.max(1, count === 1 ? 1 : i), last = own.frame >= own.frames - 1
      Object.assign(own, { frames: i + 1, changed: true, left: answer.left, time: [Math.round(detect / n), Math.round(reading / n), answer.device === 'webgpu'] })
      if (blob) own.picture = gallery(k => image(urls[k]), i + 1, 2)
      if (last) { own.frame = i; follow(own) }  // somebody who went back to look at an earlier frame stays there
      if (tab === 'own') { busy(t.reading(i + 1, count), (i + 1) / count); draw() }
      i++
    }
    if (!own?.frames) own = null  // stopped before anything was read
    else {
      // A plate seen once on a long video is most often a mistake of the detector.
      if (own.frames > 4) own.tracks = own.tracks.filter(k => k.seen.length > 1)
      if (!own.tracks.includes(own.track)) own.track = own.tracks[0]
      own.changed = true
      if (i < total) notice('own', 'stopped', { calm: true, args: [i, total], actions: own.track ? ['again'] : ['again', 'another'] })
      else if (!own.track) notice('own', total > 1 ? 'noneVideo' : 'none', { calm: true, actions: ['another'] })
    }
  } catch (error) { trouble(error, opened, mine) }
  finish(mine)
}

// ------------------------------------------------------------------------------------------- buttons
for (const b of document.querySelectorAll('[data-tab]')) b.addEventListener('click', () => show(b.dataset.tab))
document.querySelector('.tabs').addEventListener('keydown', e => {
  const to = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
  if (to) { e.preventDefault(); show(TABS[(TABS.indexOf(tab) + to + 3) % 3], { focus: true }) }
})
addEventListener('popstate', () => show(tabOf(location.hash), { past: true }))
for (const b of document.querySelectorAll('[data-lang]')) b.addEventListener('click', () => { speak(b.dataset.lang); remember('lang', lang); show(tab) })
$('theme').addEventListener('click', () => { const root = document.documentElement; remember('theme', root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark') })
$('back').addEventListener('click', () => { pause(); go(session().frame - 1) })
$('next').addEventListener('click', () => { pause(); go(session().frame + 1) })
$('play').addEventListener('click', play)
$('seek').addEventListener('input', e => { pause(); go(+e.target.value) })
for (const id of ['choose', 'another']) $(id).addEventListener('click', ACTIONS.another)
$('file').addEventListener('change', e => { const [file] = e.target.files; e.target.value = ''; if (file) read(file) })
$('take').addEventListener('click', () => read(frameOfExample(64)))
$('live').addEventListener('click', () => read(frameOfExample(example.frame)))
const voted = track => votes(track)[Math.max(0, lookAt(track, session().frame))].text
$('copy').addEventListener('click', () => copy($('copy'), voted(session().track)))
$('copy-all').addEventListener('click', () => copy($('copy-all'), own.tracks.map(k => votes(k).at(-1).text).join('\n')))
$('stop').addEventListener('click', () => { if (work) { work.stopped = true; $('busy').hidden = true; if (!own?.frames) { work = null; if (own) notice('own', 'stoppedEarly', { calm: true, actions: ['again', 'another'] }); draw() } } })
const stage = $('frame'), dragged = e => { if (tab !== 'accuracy') { e.preventDefault(); if (tab === 'own') $('drop').classList.toggle('over', e.type === 'dragover') } }
for (const name of ['dragover', 'dragleave']) stage.addEventListener(name, dragged)
stage.addEventListener('drop', e => { dragged(e); const [file] = e.dataTransfer.files; if (file) read(file) })
new ResizeObserver(() => { const s = session(); if (s && tab !== 'accuracy') drawMarks(s) }).observe(stage)

// ------------------------------------------------------------------------------------------- start
speak(recall('lang') || (navigator.language?.startsWith('uk') ? 'uk' : 'en'))
show(tabOf(location.hash), { past: true })
await openExample()
