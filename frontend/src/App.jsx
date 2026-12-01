// SkyAlert: the overview (concept 07) and the map view (concept 05), with one map underneath both.
// State lives here; the overview ⇄ map morph works on the rendered DOM (measure, then animate), like the prototype did.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import L from 'leaflet'
import Overview from './components/Overview.jsx'
import MapView from './components/MapView.jsx'
import MapStage from './components/MapStage.jsx'
import ResultsDialog from './components/ResultsDialog.jsx'
import Loader from './components/Loader.jsx'
import { RISK, REDUCE, countUp, rollCoords, store } from './lib/format.js'
import { SAMPLE, sketchBounds, sketchToLatLng } from './lib/sample.js'
import { MODEL, modelBounds } from './lib/model.js'
import { US, buildLive, clusterAround } from './lib/live.js'
import { getFires, getFloodAlerts, getFloodDetection, getFloods, getForecast, getModelStatus } from './lib/api.js'
import { buildFloodLive } from './lib/floodLive.js'
import { SPREAD_EXAMPLES, forecastFocus } from './lib/spreadExamples.js'

const TOP_N = 5                                                   // the map view zooms to the 5 highest-index fires; the list still shows all of them
const MOVE = 740                                                  // ms the shared pieces take to fly between layouts
const FULL = 'inset(0px 0px 0px 0px round 0px)'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const PHONE = matchMedia('(max-width: 820px)')                    // the phone layout in app.css

export default function App() {
  const [theme, setTheme] = useState(() => store.get('theme') || 'light')   // light unless you've picked dark before; the system theme is ignored
  const [hz, setHzState] = useState('fire')
  const [sel, setSel] = useState(0)
  const [focus, setFocus] = useState(false)                       // map view zoomed to one picked fire instead of the top 5
  const [mode, setModeState] = useState('live')                   // Fire: 'live' (today), 'model' (the detector on a past fire) or 'spread' (the spread model on a past fire). Flood: 'live' (today's river gauges) or 'detect' (the flood detector on a past flood)
  const [mSel, setMSel] = useState(0)
  const [layers, setLayers] = useState({ observed: true, predicted: true, context: true })
  const [mLayers, setMLayers] = useState({ sat: false, label: true, model: true })
  const [spSel, setSpSel] = useState(0)                           // which past fire the spread model is shown on (lib/spreadExamples.js)
  const [spFc, setSpFc] = useState(null)                          // its forecast from /api/spread-forecast?day=, null while loading
  const [fd, setFd] = useState(null)                              // the flood detector's saved results from /api/flood-detection, null while loading
  const [fdSel, setFdSel] = useState(0)                           // which past flood is shown
  const [fdCompare, setFdCompare] = useState(true)                // colour the map by right / missed / false alarm against the real flood
  const [hoverDot, setHoverDot] = useState(null)                  // [lat, lon] of the fire dot under the pointer (clickable)
  const [pendingDot, setPendingDot] = useState(null)              // [lat, lon] of the dot you clicked, while it loads
  const [live, setLive] = useState(null)                          // today's fire data, built from /api/fires + /api/fire-context
  const [fires, setFires] = useState([])
  const [floodLive, setFloodLive] = useState(null)                // today's flooding river gauges, built from /api/floods (sample data until it arrives)
  const [floodAlerts, setFloodAlerts] = useState(null)            // active NWS flood alerts (GeoJSON) from /api/flood-alerts
  const [modelStatus, setModelStatus] = useState({ ready: false })
  const [phase, setPhase] = useState('loading')                   // loading → fading (loader fades out) → ready
  const [banner, setBanner] = useState(null)
  const [busyText, setBusyText] = useState(null)
  const [announce, setAnnounce] = useState('')
  const [dsOpen, setDsOpen] = useState(false)
  const [map, setMapState] = useState(null)

  const app = useRef(null), ov = useRef(null), mv = useRef(null), fly = useRef(null), mapRef = useRef(null)
  const view = useRef('ov'), busy = useRef(false), liveSeq = useRef(0), flyT = useRef(0)
  const area = useRef(L.latLngBounds(US))                         // the area the fire list covers: the whole US at first, then what's on the map
  const pick = useRef(null)                                       // a clicked fire dot or spot, which joins the list
  const ownMove = useRef(false), ownMoveT = useRef(0), areaT = useRef(0)   // ownMove: the app is moving the map itself, so don't re-list
  const D = hz === 'fire' ? live || SAMPLE.fire : floodLive || SAMPLE.flood
  const S = useRef({}); S.current = { hz, sel, focus, mode, D, fires, modelStatus, spSel, spFc, fd, fdSel }   // latest state for the imperative code below
  const setMap = (m) => { mapRef.current = m; setMapState(m) }

  useLayoutEffect(() => { document.documentElement.dataset.theme = theme }, [theme])

  // ---------- where the map should look ----------
  const rel = (el) => { const a = app.current.getBoundingClientRect(), r = el.getBoundingClientRect(); return { x: r.left - a.left, y: r.top - a.top, w: r.width, h: r.height } }
  const clipOf = (r) => `inset(${r.y}px ${app.current.clientWidth - r.x - r.w}px ${app.current.clientHeight - r.y - r.h}px ${r.x}px round 14px)`
  const slot = () => ov.current.querySelector('.ov-slot')
  function bounds() {
    const { hz, mode, D, sel, focus } = S.current
    if (hz === 'fire' && mode === 'model') return L.latLngBounds(modelBounds())
    if (hz === 'fire' && mode === 'spread') {                     // the past fire's 64 × 64 pixel forecast area
      const fc = S.current.spFc, ex = SPREAD_EXAMPLES[S.current.spSel]
      return fc && fc.status === 'ok' ? L.latLngBounds([fc.bounds.south, fc.bounds.west], [fc.bounds.north, fc.bounds.east]) : L.latLng(ex.lat, ex.lon).toBounds(64000)
    }
    if (hz === 'flood' && mode === 'detect') {                    // the past flood's radar image
      const ex = S.current.fd && S.current.fd.examples[S.current.fdSel]
      if (ex) { const [w, s, e, n] = ex.bounds; return L.latLngBounds([s, w], [n, e]) }
    }
    const it = D.items[sel]
    if (view.current === 'mv' && focus) return it.fc && it.fc.status === 'ok' ? forecastFocus(it.fc).bounds : L.latLng(it.latlng || sketchToLatLng(hz, it.pos)).toBounds(30000)   // a fire picked from the list: close on its forecast squares, else ~30 km around it
    if (D.live) return view.current === 'mv' && D.items.length ? L.latLngBounds(D.items.slice(0, TOP_N).map((x) => x.latlng)).pad(0.15) : area.current
    if (D.floodLive) return view.current === 'mv' && !D.items[0].none ? L.latLngBounds(D.items.slice(0, TOP_N).map((x) => x.latlng)).pad(0.15) : L.latLngBounds(US)   // the 5 worst gauges, or the whole US
    return L.latLngBounds(sketchBounds(hz))
  }
  function pads() {                                               // the part of the map the current layout leaves visible
    const W = app.current.clientWidth, H = app.current.clientHeight
    if (view.current === 'ov') { const r = rel(slot()); return { tl: [r.x + 12, r.y + 12], br: [W - r.x - r.w + 12, H - r.y - r.h + 12] } }
    const q = (c) => mv.current.querySelector(c), a = rel(q('.fp1')), b = rel(q('.fp2')), c = rel(q('.fp3'))
    if (c.w > 0 && !PHONE.matches) { const left = a.x + a.w + 20, right = W - b.x + 20; return { tl: [W - left - right > 260 ? left : 24, 24], br: [right, H - c.y + 20] } }   // desktop: between the three panels
    const top = Math.max(a.y + a.h, c.w > 0 && c.y < H / 2 ? c.y + c.h : 0)   // phone: the past-fire and past-flood views stack a second panel under the top one
    return { tl: [12, top + 10], br: [12, H - b.y + 10] }         // phone: between the top and bottom panels
  }
  function fitView(animate) {
    const m = mapRef.current
    if (!m) return
    // Moves the app makes itself must not re-list the fires (that would move the map again). Flag them
    // before anything moves (invalidateSize can fire moveend at once) and release the flag only after
    // the fit or flight has ended
    ownMove.current = true
    clearTimeout(ownMoveT.current)
    const release = (ms) => { clearTimeout(ownMoveT.current); ownMoveT.current = setTimeout(() => { ownMove.current = false }, ms) }
    const { tl, br } = pads(), { hz, mode, D, focus } = S.current
    m.invalidateSize(false)
    const o = { paddingTopLeft: tl, paddingBottomRight: br, ...(view.current === 'mv' && mode === 'live' && (D.live || D.floodLive || focus) ? { maxZoom: focus ? 14 : 9 } : {}) }   // one picked fire zooms in close; the top 5 are capped so close-together fires don't zoom to street level
    if (animate && !REDUCE.matches) {
      const el = m.getContainer(), land = () => { clearTimeout(flyT.current); el.classList.remove('is-flying') }
      el.classList.add('is-flying')                               // the dot canvas is CSS-scaled mid-flight, so it hides until the flight ends
      clearTimeout(flyT.current); flyT.current = setTimeout(land, 1500)   // safety net if moveend never comes
      m.once('moveend', land)
      m.once('moveend', () => release(80))                        // the flight has landed
      release(1800)                                               // safety net if moveend never comes
      m.flyToBounds(bounds(), { ...o, duration: 0.85, easeLinearity: 0.4 })
    } else {
      m.fitBounds(bounds(), { ...o, animate: false })             // moveend fires during this call
      release(80)
    }
  }

  function layoutMap() {
    const m = mapRef.current
    if (!m || !ov.current) return
    m.getContainer().style.clipPath = view.current === 'ov' ? clipOf(rel(slot())) : 'none'
    fitView(false)
  }

  // ---------- the overview ⇄ map view morph ----------
  async function go(to) {
    if (busy.current || to === view.current) return
    if (to === 'ov' && S.current.mode !== 'live') flushSync(() => setModeState('live'))   // the overview always describes today's live map
    busy.current = true
    const toMap = to === 'mv', from = toMap ? ov.current : mv.current, next = toMap ? mv.current : ov.current, mapEl = mapRef.current?.getContainer()
    const k = REDUCE.matches ? 0.001 : 1, A = []
    const anim = (el, kf, o) => { const a = el.animate(kf, { duration: o.d * k, delay: (o.delay || 0) * k, easing: o.e || 'cubic-bezier(.65, 0, .35, 1)', fill: 'both' }); A.push(a); return a }
    const visible = (r) => r && r.w > 0 && r.h > 0
    const textEl = (el) => { const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, { acceptNode: (t) => t.textContent.trim() ? 1 : 3 }); return w.nextNode()?.parentElement || el }   // the first element that actually holds text
    const fontPx = (el) => parseFloat(getComputedStyle(textEl(el)).fontSize)
    const pieces = (layer) => [...layer.querySelectorAll('[data-k], .pc')].filter((el) => !el.parentElement.closest('[data-k], .pc'))   // leaf pieces only: a child moves with its parent
    const numStyle = (el) => { const cs = getComputedStyle(el), p = getComputedStyle(el.querySelector('.pct')); return { r: rel(el), v: +el.querySelector('.fn').textContent, fs: cs.fontSize, fw: cs.fontWeight, ls: cs.letterSpacing, c: cs.color, pfs: p.fontSize, pml: p.marginLeft, pc: p.color, pfw: p.fontWeight, pls: p.letterSpacing } }
    from.inert = true

    // 1. measure the layout we are leaving
    const oldP = pieces(from), oldR = new Map(oldP.map((el) => [el, rel(el)]))
    const oldNum = from.querySelector('.num'), oN = numStyle(oldNum)
    const slotR = toMap ? rel(slot()) : null

    // 2. show the new layout underneath the old one and measure it
    next.hidden = false
    view.current = to
    flushSync(() => setFocus(false))                              // opening the map view shows the top 5 again
    const newP = pieces(next), newR = new Map(newP.map((el) => [el, rel(el)]))
    const newNum = next.querySelector('.num'), nN = numStyle(newNum)
    const oldByK = new Map(oldP.filter((el) => el.dataset.k && visible(oldR.get(el))).map((el) => [el.dataset.k, el]))
    const panels = [...mv.current.querySelectorAll('.fp')].map((fp) => ({ bg: fp.querySelector('.pbg'), f: rel(fp), a: rel(fp.querySelector(fp.dataset.anchor)) }))
    const slotTo = toMap ? null : rel(slot())
    mapRef.current?.scrollWheelZoom[toMap ? 'enable' : 'disable']()
    fitView(true)

    const lead = toMap ? 0 : 150                                  // going back, the panels fold up first
    const sharedOld = new Set(), sharedNew = new Set()

    // 3. pieces in both layouts fly from the old spot to the new one, cross-fading on the way
    for (const el of newP) {
      const o = el.dataset.k && oldByK.get(el.dataset.k), n = newR.get(el)
      if (!o || !visible(n)) continue
      const r = oldR.get(o), s = fontPx(o) / fontPx(el)   // scale by text size, not box height: a piece that wraps to 2 rows in one layout would otherwise blow up 2x
      sharedOld.add(o); sharedNew.add(el)
      anim(el, [{ transform: `translate(${r.x - n.x}px, ${r.y - n.y}px) scale(${s})`, opacity: 0 }, { opacity: 0, offset: 0.3 }, { opacity: 1, offset: 0.62 }, { transform: 'none', opacity: 1 }], { d: MOVE, delay: lead })
      anim(o, [{ transform: 'none', opacity: 1 }, { opacity: 1, offset: 0.12 }, { opacity: 0, offset: 0.42 }, { transform: `translate(${n.x - r.x}px, ${n.y - r.y}px) scale(${1 / s})`, opacity: 0 }], { d: MOVE, delay: lead })
    }

    // 4. pieces only in the old layout fade out; pieces only in the new one fade in after the move
    oldP.filter((el) => !sharedOld.has(el)).forEach((el) => anim(el, [{ opacity: 1 }, { opacity: 0 }], { d: 200, e: 'ease' }))
    newP.filter((el) => !sharedNew.has(el) && visible(newR.get(el)))
      .sort((a, b) => newR.get(a).y - newR.get(b).y)
      .forEach((el, i) => anim(el, [{ opacity: 0, transform: 'translateY(8px)' }, { opacity: 1, transform: 'none' }], { d: 360, delay: (toMap ? 640 : 560) + Math.min(i * 22, 260), e: 'cubic-bezier(.2, .7, .2, 1)' }))

    // 5. the big number shrinks (or grows) into place and counts to its new value
    oldNum.style.visibility = newNum.style.visibility = 'hidden'
    const F = fly.current, fn = F.querySelector('.fn'), fp = F.querySelector('.pct')
    fp.textContent = next.querySelector('.num .pct').textContent
    F.hidden = false
    anim(F, [
      { transform: `translate(${oN.r.x}px, ${oN.r.y}px)`, fontSize: oN.fs, fontWeight: oN.fw, letterSpacing: oN.ls, color: oN.c },
      { transform: `translate(${nN.r.x}px, ${nN.r.y}px)`, fontSize: nN.fs, fontWeight: nN.fw, letterSpacing: nN.ls, color: nN.c },
    ], { d: MOVE + 60, delay: lead })
    anim(fp, [{ fontSize: oN.pfs, marginLeft: oN.pml, color: oN.pc, fontWeight: oN.pfw, letterSpacing: oN.pls }, { fontSize: nN.pfs, marginLeft: nN.pml, color: nN.pc, fontWeight: nN.pfw, letterSpacing: nN.pls }], { d: MOVE + 60, delay: lead })   // weight + spacing too, so "/100" lands without a jump
    countUp(fn, oN.v, nN.v, (MOVE + 60) * k, lead * k)

    // 6. each panel's box grows out from the data that just landed in it (and folds back into it on the way out)
    panels.forEach(({ bg, f, a }, i) => {
      const p = 10
      if (!visible(f) || !visible(a)) return
      const small = { top: `${a.y - f.y - p}px`, left: `${a.x - f.x - p}px`, right: `${f.x + f.w - a.x - a.w - p}px`, bottom: `${f.y + f.h - a.y - a.h - p}px`, borderRadius: '10px' }
      const full = { top: '0px', left: '0px', right: '0px', bottom: '0px', borderRadius: '16px' }
      if (toMap) anim(bg, [{ ...small, opacity: 0 }, { ...small, opacity: 1, offset: 0.2 }, { ...full, opacity: 1 }], { d: 580, delay: 340 + i * 60 })
      else anim(bg, [{ ...full, opacity: 1 }, { ...small, opacity: 1, offset: 0.7 }, { ...small, opacity: 0 }], { d: 380 })
    })

    // 7. the map opens out of its slot (or closes back into it) and re-centres
    if (mapEl) anim(mapEl, toMap ? [{ clipPath: clipOf(slotR) }, { clipPath: FULL }] : [{ clipPath: FULL }, { clipPath: clipOf(slotTo) }], { d: MOVE + 80, delay: lead })

    await Promise.all(A.map((a) => a.finished)).catch(() => {})
    from.hidden = true
    next.inert = false
    if (mapEl) mapEl.style.clipPath = toMap ? 'none' : clipOf(slotTo)
    oldNum.style.visibility = newNum.style.visibility = ''
    F.hidden = true
    A.forEach((a) => a.cancel())
    busy.current = false
    next.querySelector('[data-k="cta"]')?.focus({ preventScroll: true })
    const d = S.current.D, it = d.items[S.current.sel]
    setAnnounce(toMap ? `Map view. ${d.region}: ${d.prob} percent ${d.regionLabel}, ${RISK[d.risk]} risk.` : `Overview. ${it.name}: ${it.prob} percent.`)
  }

  // ---------- live data ----------
  // opts.cached: reuse the forecasts already shown and mark new fires as still running (fast); opts.busy: the status text
  async function refreshLive(selIdx = 0, keepId = null, opts = {}) {
    const seq = ++liveSeq.current
    setBusyText((t) => opts.busy || (t && t.startsWith('Running') ? t : 'Updating fires…'))
    const d = await buildLive({ fires: S.current.fires, bounds: area.current, modelStatus: S.current.modelStatus,
      withModel: opts.cached ? 'cached' : true, reuse: S.current.D.items || [], pick: pick.current })
    if (seq !== liveSeq.current) return false                     // a newer click or move already replaced this one
    while (busy.current) await sleep(80)                          // never rebuild the layout mid-transition
    setBusyText(null)
    const ci = d.items.findIndex((x) => x.clicked)
    const ki = keepId ? d.items.findIndex((x) => x.id === keepId) : -1   // after a move, stay on the fire you had picked if it's still listed
    setLive(d)
    if (S.current.hz !== 'fire') return
    const i = ci >= 0 ? ci : ki >= 0 ? ki : Math.min(selIdx, d.items.length - 1)
    setSel(i)
    setAnnounce(`${d.items.length} spots shown. ${d.items[i].name}: ${d.items[i].pending ? 'forecast running' : `${d.items[i].prob} percent`}, ${RISK[d.items[i].risk]}.`)
    return true
  }

  const started = useRef(false)
  useEffect(() => {                                               // first load: today's fires, then weather for the strongest; the model fills in after
    if (started.current) return
    started.current = true
    ;(async () => {
      let ms = { ready: false }, ok = false
      try {
        const f = await getFires()
        ms = await getModelStatus()
        S.current.fires = f; S.current.modelStatus = ms
        const d = await buildLive({ fires: f, bounds: area.current, modelStatus: ms, withModel: false })
        setFires(f); setModelStatus(ms); setLive(d)
        ok = true
      } catch (err) {
        setBanner(err.message || String(err))
      }
      setPhase('fading')
      setTimeout(() => setPhase('ready'), 400)
      if (ok && ms.ready) { setBusyText("Running the spread model on today's data…"); refreshLive(0) }
    })()
  }, [])

  useEffect(() => {                                               // today's floods load beside the fires; the flood view shows sample data until they arrive
    let alive = true
    ;(async () => {
      while (alive) {                                             // the backend's first download takes ~30 s (minutes if NOAA is rate-limiting), so keep asking
        let d = null
        try { d = await getFloods() } catch { /* backend not up: the banner already says so */ }
        if (d && d.status === 'ok') {
          const fl = buildFloodLive(d)
          while (busy.current) await sleep(80)                    // never swap the data mid-transition
          if (!alive) return
          flushSync(() => { setFloodLive(fl); if (S.current.hz === 'flood') setSel(0) })
          if (S.current.hz === 'flood' && S.current.mode === 'live') fitView(true)
          getFloodAlerts().then((a) => { if (alive) setFloodAlerts(a) }).catch(() => {})
          return
        }
        await sleep(10000)
      }
    })()
    return () => { alive = false }
  }, [])                                                          // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- first layout, and keeping the map fitted ----------
  const shown = phase !== 'loading'
  useLayoutEffect(() => { if (shown && mv.current && view.current === 'ov') { mv.current.hidden = true; mv.current.inert = true } }, [shown])
  useEffect(() => {
    if (!shown || !map) return
    layoutMap()
    document.fonts?.ready.then(() => { if (!busy.current) layoutMap() })
    let raf = 0
    const ro = new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { if (!busy.current) layoutMap() }) })
    ro.observe(app.current)
    return () => { ro.disconnect(); cancelAnimationFrame(raf) }
  }, [shown, map])                                                // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- the fire list follows the map, and a clicked fire joins it ----------
  function visibleArea() {                                        // the part of the map the panels leave uncovered
    const m = mapRef.current, { tl, br } = pads(), W = app.current.clientWidth, H = app.current.clientHeight
    return L.latLngBounds(m.containerPointToLatLng(tl), m.containerPointToLatLng([W - br[0], H - br[1]]))
  }
  const liveMapOn = () => { const { hz, mode, D } = S.current; return hz === 'fire' && mode === 'live' && D.live && view.current === 'mv' }
  const dotsOn = () => { const { hz, mode, D } = S.current; return hz === 'fire' && mode === 'live' && D.live }   // fire dots can be clicked (either view)
  const HIT_PX = 14                                               // a dot counts as clicked or hovered within this many pixels; the nearest wins
  const dotPts = useRef(null)                                     // every fire dot's screen position, worked out once per map view
  function nearestDot(point) {
    const m = mapRef.current, fires = S.current.fires
    if (!dotPts.current || dotPts.current.fires !== fires) dotPts.current = { fires, pts: fires.map((f) => m.latLngToContainerPoint([f.latitude, f.longitude])) }
    let near = null, best = HIT_PX * HIT_PX
    dotPts.current.pts.forEach((p, i) => { const dx = p.x - point.x, dy = p.y - point.y, d = dx * dx + dy * dy; if (d < best) { best = d; near = fires[i] } })
    return near
  }
  async function loadPick() {                                     // a clicked fire: in the list at once, its forecast right after
    const mine = pick.current
    setPendingDot(mine.latlng)
    const ok = await refreshLive(0, null, { cached: true, busy: 'Loading the fire you clicked…' })
    if (ok && pick.current === mine && S.current.modelStatus.ready) await refreshLive(0, null, { busy: 'Running the spread model on the fire you clicked…' })
    if (pick.current === mine) setPendingDot(null)                 // a newer click owns the ring otherwise
  }
  useEffect(() => {
    if (!map) return
    const onMoveEnd = () => {                                     // you panned or zoomed: list the fires now in view
      if (ownMove.current || busy.current || !liveMapOn()) return
      clearTimeout(areaT.current)
      areaT.current = setTimeout(() => {
        if (ownMove.current || busy.current || !liveMapOn()) return
        area.current = visibleArea()
        if (pick.current && !area.current.contains(pick.current.latlng)) pick.current = null   // a clicked fire you moved away from leaves the list
        const { D, sel } = S.current
        refreshLive(0, D.items[sel] && D.items[sel].id)
      }, 600)
    }
    const onClick = (e) => {                                      // a fire dot (nearest within 14 px) or any other spot joins the list, as in the prototype
      if (busy.current || !dotsOn()) return
      const near = nearestDot(e.containerPoint)
      if (view.current === 'ov' && !near) return                  // in the overview's small map, only fire dots react
      pick.current = near ? clusterAround(S.current.fires, near) : { latlng: [e.latlng.lat, e.latlng.lng], clickedSpot: true }
      setHoverDot(null)
      setFocus(false)
      if (view.current === 'ov') go('mv')                         // a dot clicked in the overview opens the map view on it
      loadPick()
    }
    let raf = 0, last = null
    const onMouseMove = (e) => {                                  // pointer + ring when a dot is within reach
      last = e.containerPoint
      if (raf) return
      raf = requestAnimationFrame(() => {
        raf = 0
        const near = !busy.current && dotsOn() && !map.dragging?.moving?.() ? nearestDot(last) : null
        map.getContainer().classList.toggle('dot-hover', !!near)
        setHoverDot((h) => (near ? (h && h[0] === near.latitude && h[1] === near.longitude ? h : [near.latitude, near.longitude]) : null))
      })
    }
    const onMouseOut = () => { map.getContainer().classList.remove('dot-hover'); setHoverDot(null) }
    const forget = () => { dotPts.current = null }                // dots moved on screen: re-project on the next hover
    map.on('moveend', onMoveEnd)
    map.on('click', onClick)
    map.on('mousemove', onMouseMove)
    map.on('mouseout', onMouseOut)
    map.on('move zoom resize viewreset', forget)
    return () => {
      map.off('moveend', onMoveEnd); map.off('click', onClick); map.off('mousemove', onMouseMove); map.off('mouseout', onMouseOut)
      map.off('move zoom resize viewreset', forget); clearTimeout(areaT.current); cancelAnimationFrame(raf)
    }
  }, [map])                                                       // eslint-disable-line react-hooks/exhaustive-deps

  // ---------- the spread model on a past fire ----------
  const spSeq = useRef(0)
  function loadSpread(i) {                                        // the past fire's forecast, and what burned the next day
    const seq = ++spSeq.current, ex = SPREAD_EXAMPLES[i]
    setSpFc(null)
    setBusyText('Running the spread model on a past fire…')
    getForecast(ex.lat, ex.lon, ex.day).then((fc) => {
      if (seq !== spSeq.current) return                           // another fire was picked meanwhile
      setBusyText(null)
      flushSync(() => setSpFc(fc))
      if (S.current.mode === 'spread' && view.current === 'mv') fitView(true)
      setAnnounce(fc.status === 'ok' && fc.check
        ? `${ex.label}: the model forecast ${fc.check.new_fire_caught_pixels} of ${fc.check.new_fire_pixels} pixels of new fire.`
        : `${ex.label}: ${fc.note || 'forecast unavailable'}.`)
    })
  }

  // ---------- the flood detector on a past flood ----------
  function loadFlood() {                                          // the saved results and their scores (asked once)
    if (S.current.fd) return
    setBusyText('Loading the flood detector’s results…')
    getFloodDetection().then((d) => {
      setBusyText(null)
      flushSync(() => setFd(d))
      if (S.current.hz === 'flood' && S.current.mode === 'detect' && view.current === 'mv') fitView(true)
      setAnnounce(d.examples.length ? `${d.examples.length} past flood${d.examples.length > 1 ? 's' : ''} from the flood detector.` : 'No saved flood results yet.')
    })
  }

  // ---------- actions ----------
  const act = {
    setHz(h) {
      if (busy.current || h === S.current.hz) return
      flushSync(() => { setHzState(h); setSel(0); setModeState('live'); setFocus(false) })
      const lay = view.current === 'ov' ? ov.current : mv.current
      lay.classList.remove('is-swapping'); void lay.offsetWidth; lay.classList.add('is-swapping')   // re-render fade after a fire / flood switch
      setTimeout(() => lay.classList.remove('is-swapping'), 500)
      fitView(true)
      setAnnounce(`${h === 'fire' ? 'Fire' : 'Flood'} mode.`)
    },
    toggleTheme() { setTheme((t) => { const n = t === 'dark' ? 'light' : 'dark'; store.set('theme', n); return n }) },
    openData() { setDsOpen(true) },
    focusMap() { go('mv') },
    back() { go('ov') },
    openModel() { if (busy.current) return; flushSync(() => setModeState('spread')); loadSpread(S.current.spSel); go('mv') },   // the detector tab is gone, so this opens the spread model on a past fire
    setMode(m) {
      if (busy.current || m === S.current.mode) return
      flushSync(() => { setModeState(m); setFocus(false); if (m === 'detect') setFdSel(0) })   // past floods always open on the first one
      if (m === 'spread') loadSpread(S.current.spSel)
      if (m === 'detect') loadFlood()
      fitView(true)
      setAnnounce(m === 'model' ? 'Showing the fire detector on a past fire, Sequoia National Forest, August 2020.'
        : m === 'spread' ? `Showing the spread model on a past fire, ${SPREAD_EXAMPLES[S.current.spSel].label}.`
        : m === 'detect' ? 'Showing the flood detector on a past flood.' : S.current.hz === 'flood' ? (S.current.D.floodLive ? "Showing today's flooding rivers." : 'Showing the sample flood forecast.') : "Showing today's live fires.")
    },
    setFdCompare(v) { setFdCompare(v) },
    selectFlood(i) {
      if (busy.current || i === S.current.fdSel) return
      flushSync(() => setFdSel(i))
      fitView(true)
      const ex = S.current.fd.examples[i]
      setAnnounce(`${ex.countries || ex.event}: the model mapped ${ex.flood_km2} square kilometres of flood.`)
    },
    selectSpread(i) {
      if (busy.current || i === S.current.spSel) return
      flushSync(() => setSpSel(i))
      loadSpread(i)
    },
    zoomToForecast() {                                            // fly in close on the selected fire's forecast squares (burning, likely, possible)
      const it = S.current.D.items[S.current.sel], m = mapRef.current
      if (busy.current || !m || !it || !it.fc || it.fc.status !== 'ok') return
      const { tl, br } = pads()
      ownMove.current = true                                      // the fire list stays as it is for this move
      clearTimeout(ownMoveT.current)
      ownMoveT.current = setTimeout(() => { ownMove.current = false }, 2000)
      m.once('moveend', () => { clearTimeout(ownMoveT.current); ownMoveT.current = setTimeout(() => { ownMove.current = false }, 80) })
      m.flyToBounds(forecastFocus(it.fc).bounds, { paddingTopLeft: [tl[0], tl[1] + 44], paddingBottomRight: br, maxZoom: 14, duration: REDUCE.matches ? 0 : 0.85 })   // + room above for the marker's stem
    },
    selectTile(i) {
      if (busy.current) return
      setMSel(i)
      const r = MODEL.detector.rows[i]
      setAnnounce(`Tile ${i + 1}: caught ${r.found} of ${r.label} fire pixels.`)
    },
    select(i) {
      if (busy.current) return
      const { D, sel, hz, mode, focus } = S.current
      const flyTo = view.current === 'mv' && !(hz === 'fire' && mode === 'model')   // in the map view, picking a fire flies to it
      if (i === sel) { if (flyTo) { flushSync(() => setFocus(!focus)); fitView(true) } return }   // same fire again: toggle between it and the top 5
      const prev = D.items[sel], it = D.items[i]
      flushSync(() => { setSel(i); if (flyTo) setFocus(true) })
      if (flyTo) fitView(true)
      if (view.current === 'ov' && !REDUCE.matches && Number.isFinite(prev.prob) && Number.isFinite(it.prob)) countUp(ov.current.querySelector('.ov-num .fn'), prev.prob, it.prob, 420)
      if (view.current === 'mv') {
        rollCoords(mv.current.querySelector('.selp-id'), prev.id, it.id, 600)
        const fwi = mv.current.querySelector('.fwi-n')                // fire-weather index counts from the last fire's score
        if (fwi && Number.isFinite(prev.fwi) && !REDUCE.matches) countUp(fwi, prev.fwi, it.fwi, 600)
      }
      setAnnounce(`${it.name} selected: ${it.prob} percent, ${RISK[it.risk]} risk.`)
    },
    setLayer(k, v) { setLayers((l) => ({ ...l, [k]: v })) },
    setMLayer(k, v) { setMLayers((l) => ({ ...l, [k]: v })) },
    zoomIn() { mapRef.current?.zoomIn() },
    zoomOut() { mapRef.current?.zoomOut() },
  }
  const actRef = useRef(act); actRef.current = act

  useEffect(() => {                                               // Escape leaves the map view (the dialog handles its own keys)
    const onKey = (e) => { if (e.key === 'Escape' && view.current === 'mv' && !document.querySelector('dialog[open]')) actRef.current.back() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [])

  const s = { floodAlerts, D, hz, sel, focus, mode, mSel, layers, mLayers, theme, fires, modelStatus, spSel, spFc, fd, fdSel, fdCompare, hoverDot, pendingDot }
  return <>
    {shown && (
      <div className="app" ref={app} data-hz={hz}>
        <MapStage s={s} act={act} setMap={setMap} />
        <Overview ref={ov} s={s} act={act} />
        <MapView ref={mv} s={s} act={act} />
        <div className="flyer" ref={fly} aria-hidden="true" hidden><span className="fn" /><span className="pct" /></div>
        <div className="sr-only" aria-live="polite">{announce}</div>
        {busyText && <div className="busy-dot" role="status">{busyText}</div>}
      </div>
    )}
    <ResultsDialog open={dsOpen} hz={hz} onClose={() => { setDsOpen(false); document.querySelector(`.layer:not([hidden]) [data-act="data"]`)?.focus({ preventScroll: true }) }}
      onShowFire={() => { setDsOpen(false); actRef.current.setHz('fire'); setTimeout(() => setDsOpen(true)) }} />
    {phase !== 'ready' && <Loader out={phase === 'fading'} />}
    {banner && <div className="banner" role="status">Live data isn't available ({banner}), so this is sample data. Start the backend with <code>python -m backend.dashboard</code>, then reload.</div>}
  </>
}
