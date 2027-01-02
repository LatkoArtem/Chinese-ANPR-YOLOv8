/** The "Accuracy" tab: the numbers of results.json, which evaluate_reader.py writes from the measurements. */
import { province as named } from './text.js'

const TEXT = {
  en: {
    chain: 'of the plates on 8,000 set-aside real photos are read with no mistake at all', old: 'of the same plates EasyOCR reads with no mistake', video: old => `cars of the drawn video end with the right plate. With EasyOCR it was\u00a0${old}`,
    of: (a, b) => `${a} of ${b}`,
    photos: 'Real photos', photosText: 'CCPD is a public set of photos of parked cars in China, and the text of every plate is known. The photos below were set aside before training, and no plate on them was in it. A photo counts only when every character is right. CCPD keeps some photos in several parts, so 106 of these are counted more than once.',
    readers: 'This project\u2019s own network weighs 4\u00a0MB and was trained on other photos of CCPD. EasyOCR is a ready-made reader of any text, it was not trained for plates. It often takes the edge of a plate for one more character, and then all its letters move by one place. Even if that is forgiven, it reads 4.6% of the blue plates.',
    lines: 'The line through a dot is the 95% interval.',
    chainBox: 'Detector’s box', trueBox: 'True box', part: 'Part of CCPD', count: 'Photos', unit: 'photos', own: 'Own network', easy: 'EasyOCR',
    parts: { base: ['Usual photos', ''], db: ['Light', 'too dark, too bright or uneven'], blur: ['Blur', 'the camera was shaking'], fn: ['Distance', 'far away or close'], rotate: ['Turned', 'by 20 to 50 degrees'], tilt: ['Tilted', 'both ways'], weather: ['Weather', 'rain, snow or fog'], challenge: ['Hardest', 'several troubles at once'], 'all blue': ['All eight parts', ''], green: ['Green plates', 'electric cars, eight characters'], provinces: ['Extra set: other provinces', 'at most 40 photos from each'] },
    province: 'By province', provinceText: 'More than nine plates of ten in CCPD are from one province, Anhui, so a common average says little about the other provinces. Here are all set-aside photos of blue plates by the first character, with the box from the detector.', first: 'Province', rest: 'All the others', each: 'Each province separately',
    drawn: 'The drawn video', drawnText: '26 cars, 1,300 views of their plates, 56 to 204 pixels wide. The typeface of these plates was kept out of the training. The program starts to follow 25 of the cars only on their second frame, so 1,275 readings are counted.', what: 'Whole plate right', rows: ['on a single frame', 'after a vote over the whole track'],
    detector: 'The detector in the browser', detectorText: (a, b, n) => `Its weights are stored in 8 bits, so the download is 26\u00a0MB instead of 104. On ${n} of the photos it finds ${a} of the plates, ${a === b ? 'the same as the original' : `the original finds ${b}`}.`,
    licence: 'Licences', licenceText: 'The detector is trained with Ultralytics YOLOv8 and is under AGPL-3.0, here too. The code of this page and the reader are under MIT.', weights: 'Licences of the networks', code: 'Source code',
  },
  uk: {
    chain: 'номерів на 8\u00a0000 відкладених справжніх фото прочитано без жодної помилки', old: 'тих самих номерів без помилки читає EasyOCR', video: old => `машин намальованого відео мають у підсумку правильний номер. З EasyOCR було\u00a0${old}`,
    of: (a, b) => `${a} з ${b}`,
    photos: 'Справжні фото', photosText: 'CCPD: відкритий набір фото припаркованих машин у Китаї, текст кожного номера відомий. Фото нижче відкладено до навчання, і жодного номера з них у навчанні не було. Фото зараховано, лише коли правильний кожен знак. Деякі фото лежать у кількох частинах CCPD, тому 106 із них пораховано більше одного разу.',
    readers: 'Власна мережа важить 4\u00a0МБ, її навчено для цього проєкту на інших фото CCPD. EasyOCR це готовий розпізнавач будь-якого тексту, на номерах його не вчили. Він часто приймає край номера за ще один знак, і тоді всі літери зсуваються на одне місце. Навіть якщо це пробачити, він читає 4,6% синіх номерів.',
    lines: 'Лінія крізь точку це інтервал 95%.',
    chainBox: 'Рамка детектора', trueBox: 'Точна рамка', part: 'Частина CCPD', count: 'Фото', unit: 'фото', own: 'Власна мережа', easy: 'EasyOCR',
    parts: { base: ['Звичайні фото', ''], db: ['Світло', 'темно, надто яскраво або нерівно'], blur: ['Розмиття', 'камера тремтіла'], fn: ['Відстань', 'далеко або близько'], rotate: ['Поворот', 'від 20 до 50 градусів'], tilt: ['Нахил', 'в обидва боки'], weather: ['Погода', 'дощ, сніг або туман'], challenge: ['Найважчі', 'кілька завад одразу'], 'all blue': ['Усі вісім частин', ''], green: ['Зелені номери', 'електромобілі, вісім знаків'], provinces: ['Додатковий набір: інші провінції', 'щонайбільше 40 фото з кожної'] },
    province: 'За провінціями', provinceText: 'Понад дев’ять номерів із десяти в CCPD з однієї провінції, Аньхой, тож спільне середнє мало каже про решту. Тут усі відкладені фото синіх номерів за першим знаком, рамка від детектора.', first: 'Провінція', rest: 'Усі інші разом', each: 'Кожна провінція окремо',
    drawn: 'Намальоване відео', drawnText: '26 машин, 1\u00a0300 кадрів із їхніми номерами завширшки від 56 до 204 пікселів. Шрифту цих номерів у навчанні не було. За 25 машинами програма починає стежити лише з їхнього другого кадру, тому враховано 1\u00a0275 прочитань.', what: 'Весь номер правильний', rows: ['на одному кадрі', 'після голосування за весь трек'],
    detector: 'Детектор у браузері', detectorText: (a, b, n) => `Його ваги збережено у 8 бітах, тому завантажується 26\u00a0МБ замість 104. На ${n} цих фото він знаходить ${a} номерів, ${a === b ? 'стільки ж, як і початковий' : `а початковий ${b}`}.`,
    licence: 'Ліцензії', licenceText: 'Детектор навчено в Ultralytics YOLOv8, тому він, і тут теж, під AGPL-3.0. Код цієї сторінки й розпізнавач під MIT.', weights: 'Ліцензії мереж', code: 'Вихідний код',
  },
}
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e }
const svg = (tag, attributes, ...kids) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attributes) e.setAttribute(k, attributes[k]); e.append(...kids); return e }

let data, box = 'chain'

export async function show(root, lang) {
  data ??= await (await fetch('results.json')).json()
  const t = TEXT[lang], num = n => n.toLocaleString(lang === 'uk' ? 'uk-UA' : 'en-US'), pct = v => `${v.toFixed(1).replace('.', lang === 'uk' ? ',' : '.')}%`
  /** Two dots with their intervals on one line from 0 to 100. */
  const plot = (own, old) => svg('svg', { 'aria-hidden': 'true' }, ...[0, 25, 50, 75, 100].map(x => svg('line', { class: 'axis', x1: `${x}%`, x2: `${x}%`, y1: 0, y2: 28 })),
    ...[['old', old], ['own', own]].flatMap(([name, [v, a, b]]) => [svg('line', { class: `err ${name}`, x1: `${a}%`, x2: `${b}%`, y1: 14, y2: 14 }), svg('circle', { class: `dot-${name}`, cx: `${v}%`, cy: 14, r: 5 })]))
  const value = (text, name) => { const td = el('td', { className: `num ${name}`, textContent: text }); td.dataset.name = name === 'own' ? t.own : t.easy; return td }
  const count = n => { const td = el('td', { className: 'num count', textContent: num(n) }); td.dataset.unit = t.unit; return td }
  const dot = name => el('i', { className: `dot ${name}` })
  const axis = () => el('td', { className: 'plot axis-head' }, el('div', {}, ...[0, 50, 100].map(v => Object.assign(el('span', { textContent: v ? `${v}%` : '0' }), { style: `left:${v}%` }))))
  const line = (title, sub, row, name = '') => el('tr', { className: name },
    el('th', { scope: 'row' }, title, ...sub ? [el('small', { textContent: sub })] : []), count(row.photos),
    el('td', { className: 'plot' }, plot(row.own, row.old)), value(pct(row.own[0]), 'own'), value(pct(row.old[0]), 'easy'))
  const heads = (first, ...more) => el('tr', {}, el('th', { scope: 'col', className: 'first', textContent: first }), ...more,
    ...['own', 'easy'].map(name => el('th', { scope: 'col', className: 'num' }, el('span', {}, dot(name), t[name]))))
  const table = (first, rows) => el('div', { className: 'wide' }, el('table', { className: 'results' },
    el('thead', {}, heads(first, el('th', { scope: 'col', className: 'num count', textContent: t.count }), axis())), el('tbody', {}, ...rows)))
  const all = data.photos.find(r => r.part === 'all blue'), v = data.video
  // The first province of the list is the common one, the last line sums up all the others.
  const province = (r, name) => line(name ?? `${r.province} ${named(r.province, lang)}`, '', { photos: r.photos, own: r.chain.own, old: r.chain.old }), [common, ...others] = data.provinces, rest = others.pop()
  const pick = (name, text) => { const b = el('button', { type: 'button', textContent: text }); b.setAttribute('aria-pressed', box === name); b.addEventListener('click', () => { box = name; show(root, lang) }); return b }
  const row = r => ({ photos: r.photos, own: r[box].own, old: r[box].old })
  root.replaceChildren(
    el('div', { className: 'sums' }, ...[[pct(all.chain.own[0]), t.chain], [pct(all.chain.old[0]), t.old], [t.of(v.own.track, v.cars), t.video(v.easyocr.track)]].map(([big, text]) => el('div', {}, el('strong', { textContent: big }), el('p', { textContent: text })))),
    el('h2', { textContent: t.photos }), el('p', { textContent: t.photosText }), el('p', { textContent: t.readers }),
    el('div', { className: 'switch', role: 'group' }, pick('chain', t.chainBox), pick('true', t.trueBox)),
    table(t.part, data.photos.map(r => line(...t.parts[r.part], row(r), r.part === 'all blue' ? 'all' : ''))), el('p', { className: 'aside', textContent: t.lines }),
    el('h2', { textContent: t.province }), el('p', { textContent: t.provinceText }),
    table(t.first, [province(common), province(rest, t.rest)]),
    el('details', { open: !!root.querySelector('details')?.open }, el('summary', { textContent: t.each }), table(t.first, others.map(r => province(r)))),
    el('h2', { textContent: t.drawn }), el('p', { textContent: t.drawnText }),
    el('div', { className: 'wide' }, el('table', { className: 'results wordy' }, el('thead', {}, heads(t.what)), el('tbody', {},
      el('tr', {}, el('th', { scope: 'row', textContent: t.rows[0] }), value(t.of(num(v.own.frame), num(v.seen)), 'own'), value(t.of(num(v.easyocr.frame), num(v.seen)), 'easy')),
      el('tr', {}, el('th', { scope: 'row', textContent: t.rows[1] }), value(t.of(v.own.track, v.cars), 'own'), value(t.of(v.easyocr.track, v.cars), 'easy'))))),
    el('h2', { textContent: t.detector }), el('p', { textContent: t.detectorText(pct(data.detector.browser), pct(data.detector.original), num(data.detector.photos)) }),
    el('h2', { textContent: t.licence }), el('p', { textContent: t.licenceText }),
    el('p', { className: 'links' }, ...[['models/WEIGHTS.txt', t.weights], ['https://github.com/LatkoArtem/Chinese-ANPR-YOLOv8', t.code]].map(([href, text]) => el('a', { href, textContent: text }))))
}
