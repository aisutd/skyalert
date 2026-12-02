// One React Leaflet map under both layouts. The overview clips it to its slot, so the map view only widens the clip.
import { Fragment, useEffect, useMemo, useState } from 'react'
import L from 'leaflet'
import { CircleMarker, GeoJSON, ImageOverlay, MapContainer, Marker, Pane, Rectangle, SVGOverlay, TileLayer, useMap, useMapEvents } from 'react-leaflet'
import { RISK } from '../lib/format.js'
import { floodGeoURL } from '../lib/api.js'
import { MODEL } from '../lib/model.js'
import { US, heatURL, shortDay } from '../lib/live.js'
import { POINTS, WIND, rasterCells, sketchBounds, sketchToLatLng } from '../lib/sample.js'
import { drawLiveTiles, forecastFocus } from '../lib/spreadExamples.js'
import { drawFrame, onFrame, play, prepare, thrOf } from '../lib/spreadPlay.js'
import { DotLayer } from '../lib/dotLayer.js'
import { TILES } from './bits.jsx'

function FireDots({ fires }) {                                    // today's FIRMS detections on one canvas that keeps its dot size while zooming (lib/dotLayer.js)
  const map = useMap()
  useEffect(() => {
    const layer = new DotLayer(fires.map((f) => [f.latitude, f.longitude])).addTo(map)
    return () => { layer.remove() }
  }, [map, fires])
  return null
}

// 1, 2, 3… with the place name beside each. lift: you're zoomed in on the selected fire's forecast, so its marker
// stands on a short stem just north of the forecast squares instead of covering them
function NumberedMarkers({ D, hz, sel, focus, lift, onSelect }) {
  return D.items.map((it, i) => {
    if (it.none) return null                                      // "no flooding" has no place on the map
    const on = i === sel, up = on && lift
    const icon = L.divIcon({
      className: 'lm-mk' + (on ? ' on' : '') + (on && focus && !up ? ' lm-focus' : '') + (up ? ' lm-up' : ''),
      iconSize: [24, 24], iconAnchor: up ? [12, 44] : [12, 12],
      html: `<span class="lm-k">${i + 1}</span><span class="lm-lab">${it.name.replace(/</g, '&lt;')}${up ? ` · forecast for ${lift.day}` : ''}</span>`,
    })
    return <Marker key={`${hz}-${i}`} position={up ? lift.pos : it.latlng || sketchToLatLng(hz, it.pos)} icon={icon} title={`${it.name}, ${RISK[it.risk]} ${D.live ? 'fire-weather' : D.floodLive ? 'flood' : 'predicted'} risk`} zIndexOffset={on ? 500 : 0} eventHandlers={{ click: () => onSelect(i) }} />
  })
}

function SampleRaster({ hz, layers }) {                          // the sample "model output" grid, wind arrows, and observation points
  const cells = useMemo(() => rasterCells(hz), [hz])
  return <>
    <SVGOverlay bounds={sketchBounds(hz)} attributes={{ viewBox: '0 0 400 260' }} interactive={false}>
      {layers.predicted && cells.map(({ x, y, lv }) => <rect key={`${x}-${y}`} className={`m-cell l${lv}`} x={x} y={y} width="12.4" height="12.4" />)}
      {layers.context && hz === 'fire' && WIND.map(([x, y]) => <path key={`${x}-${y}`} className="m-wind" d={`M${x - 7} ${y - 5}L${x + 7} ${y + 5}M${x + 7} ${y + 5}l-5.5 0.4M${x + 7} ${y + 5}l-2.2 -5`} strokeWidth="1.2" />)}
    </SVGOverlay>
    {layers.observed && POINTS[hz].map((p, i) => hz === 'fire'
      ? <CircleMarker key={`p${i}`} center={sketchToLatLng(hz, p)} radius={4} pathOptions={{ color: '#25272C', weight: 1, fillColor: '#F5823A', fillOpacity: 1 }} interactive={false} />
      : <Marker key={`g${i}`} position={sketchToLatLng(hz, p)} icon={L.divIcon({ className: 'lm-gauge', iconSize: [11, 11] })} interactive={false} keyboard={false} />)}
  </>
}

function ModelTiles({ mSel, mLayers, onSelectTile }) {           // the detector's output, drawn where the tiles really are
  return MODEL.detector.rows.map((r, i) => {
    const n = i + 1, on = i === mSel
    return (
      <Fragment key={r.patch}>
        {mLayers.sat && <ImageOverlay url={`/model_results/det_${n}_base256.png`} bounds={r.bounds} className="m-px" />}
        {mLayers.label && <ImageOverlay url={`/model_results/det_${n}_label_mask.png`} bounds={r.bounds} className="m-px" />}
        {mLayers.model && <ImageOverlay url={`/model_results/det_${n}_model_mask.png`} bounds={r.bounds} className="m-px" opacity={mLayers.label ? 0.85 : 1} />}
        <Rectangle bounds={r.bounds} pathOptions={{ color: on ? '#25272C' : '#FFFFFF', weight: on ? 3 : 1.5, fill: true, fillOpacity: 0, dashArray: on ? null : '4 4' }} eventHandlers={{ click: () => onSelectTile(i) }} />
        <Marker position={[r.bounds[1][0], r.bounds[0][1]]} icon={L.divIcon({ className: '', iconSize: [22, 22], iconAnchor: [-4, -4], html: `<span class="m-tile-k${on ? ' on' : ''}">${n}</span>` })} title={`Tile ${n}: caught ${r.found} of ${r.label} fire pixels`} eventHandlers={{ click: () => onSelectTile(i) }} />
      </Fragment>
    )
  })
}

function SelectedForecast({ fc }) {                               // the selected live fire: burning now and tomorrow's chance as soft tiles
  const url = useMemo(() => drawLiveTiles(fc), [fc])
  return <ImageOverlay url={url} bounds={[[fc.bounds.south, fc.bounds.west], [fc.bounds.north, fc.bounds.east]]} interactive={false} />
}

const CanvasOverlay = L.ImageOverlay.extend({                    // Leaflet's image overlay, holding a canvas we redraw every frame
  _initImage() {
    const el = this._image = this._url
    el.classList.add('leaflet-image-layer')
    if (this._zoomAnimated) el.classList.add('leaflet-zoom-animated')
    el.onselectstart = L.Util.falseFn; el.onmousemove = L.Util.falseFn
  },
})

function SpreadPast({ fc, theme }) {                             // the spread model on a past fire, played from the start day to the next (lib/spreadPlay.js)
  const map = useMap(), ok = !!fc && fc.status === 'ok'
  useEffect(() => {
    if (!ok) return
    const canvas = document.createElement('canvas'), P = prepare(fc)
    const layer = new CanvasOverlay(canvas, [[fc.bounds.south, fc.bounds.west], [fc.bounds.north, fc.bounds.east]], { interactive: false }).addTo(map)
    const stop = onFrame((now) => drawFrame(canvas, P, { t: play.t, thr: thrOf(P, play.pct), night: theme === 'dark', now, showActual: play.actual }))
    return () => { stop(); layer.remove() }
  }, [map, fc, ok, theme])
  return null                                                     // the canvas layer is all it draws
}

export const FLOOD_KIND = {                                       // map colours: light theme, dark theme
  model: ['#2F8CC2', '#65BCE8'], hit: ['#2F8CC2', '#65BCE8'], miss: ['#F2A23A', '#FFC36B'], false: ['#E5483A', '#FF6F5E'],
}
function FloodPast({ ex, compare, theme }) {                      // the flood detector on a past flood: what it mapped, or how that compares with the real flood
  const truth = compare && !!(ex && ex.compare_km2), [geo, setGeo] = useState(null)
  useEffect(() => {
    if (!ex) return
    let live = true
    setGeo(null)
    fetch(floodGeoURL(ex.id, truth)).then((r) => (r.ok ? r.json() : null)).then((g) => { if (live) setGeo(g) }).catch(() => {})
    return () => { live = false }
  }, [ex, truth])
  if (!ex || !geo) return null
  const n = theme === 'dark' ? 1 : 0
  const style = (f) => { const c = FLOOD_KIND[truth ? f.properties.kind : 'model'][n]; return { color: c, weight: 0.6, opacity: 0.9, fillColor: c, fillOpacity: n ? 0.6 : 0.55 } }
  return <GeoJSON key={`${ex.id}-${truth}-${n}`} data={geo} style={style} interactive={false} />
}

// Today's floods: every river gauge at action stage or above as a dot (darker = worse; lighter on the dark map, as in
// app.css --wr1..4), under the NWS flood warnings (solid), advisories and watches (dashed)
const GAUGE = { light: ['', '#A7DDF3', '#65BCE8', '#3597CB', '#216B94'], dark: ['', '#2E5F7A', '#3597CB', '#65BCE8', '#A7DDF3'] }
function alertStyle(f, theme) {
  const c = theme === 'dark' ? '#65BCE8' : '#216B94', e = f.properties.event
  if (e.endsWith('Warning')) return { color: c, weight: 1.4, opacity: 0.9, fillColor: c, fillOpacity: 0.18 }
  if (e.endsWith('Watch')) return { color: c, weight: 1.2, opacity: 0.8, dashArray: '6 5', fillColor: c, fillOpacity: 0.05 }
  return { color: c, weight: 1, opacity: 0.7, fillColor: c, fillOpacity: 0.1 }   // advisory
}
const gaugeIcons = {}
function gaugeIcon(level, theme) {                                // a marker, not a canvas circle: it keeps its size while the map flies
  const k = `${level}-${theme}`, d = 2 * (3 + level) + 2
  return gaugeIcons[k] ??= L.divIcon({ className: 'gauge-dot', iconSize: [d, d], iconAnchor: [d / 2, d / 2],
    html: `<i style="background:${GAUGE[theme][level]};border-color:${theme === 'dark' ? '#1B1D21' : '#FFFFFF'}"></i>` })
}

function FloodToday({ D, layers, theme, alerts }) {
  return <>
    {layers.predicted && alerts && <GeoJSON key={`${alerts.features.length}-${theme}`} data={alerts} style={(f) => alertStyle(f, theme)} interactive={false} />}
    {layers.observed && D.gauges.map((g) => <Marker key={g.id} position={[g.lat, g.lon]} icon={gaugeIcon(g.level, theme)} interactive={false} keyboard={false} zIndexOffset={-1000} />)}
  </>
}

const RING = L.divIcon({ className: 'dot-ring', iconSize: [20, 20], iconAnchor: [10, 10] })
const RING_PENDING = L.divIcon({ className: 'dot-ring pending', iconSize: [20, 20], iconAnchor: [10, 10] })

// Once a forecast square (~1 km) is at least this many screen pixels tall you're "zoomed in close": the 1 km grid
// shows around the fire and the selected marker steps off the squares
const CLOSE_PX = 22
function FireLayers({ s, act }) {                                // live fires, today's floods (or the samples) inside the map, so it can follow the zoom
  const map = useMap(), [zoom, setZoom] = useState(() => map.getZoom())
  useMapEvents({ zoomend: () => setZoom(map.getZoom()) })
  const { D, hz, layers } = s, it = D.items[s.sel]
  const showFc = D.live && layers.predicted && D.modelReady
  const fc = showFc && it && it.fc && it.fc.status === 'ok' ? it.fc : null
  const area = useMemo(() => fc && forecastFocus(fc), [fc])
  let lift = null
  if (fc) {
    const [[south, west], [north, east]] = area.bounds, step = (north - south) / area.size
    if (map.project([north - step, west], zoom).y - map.project([north, west], zoom).y >= CLOSE_PX) lift = { pos: [north, (west + east) / 2], day: shortDay(fc.forecast_day) }
  }
  return <>
    {showFc && D.items.map((x, i) => {                           // the other fires' forecasts as a heat map
      if (i === s.sel || !x.fc || x.fc.status !== 'ok') return null
      const b = x.fc.bounds
      return <ImageOverlay key={`fc${i}`} url={heatURL(x.fc)} bounds={[[b.south, b.west], [b.north, b.east]]} opacity={0.9} interactive={false} />
    })}
    {/* The selected fire: crisp pixels (likely, possible, its fire outlined), like the past-fire view. It sits above
        the numbered markers (pane z 650 > markers 600), so a marker can't hide it */}
    {D.live && <Pane name="fc-selected" style={{ zIndex: 650, pointerEvents: 'none' }}>
      {fc && <SelectedForecast fc={fc} />}
    </Pane>}
    {D.live && layers.observed && <FireDots fires={s.fires} />}
    {/* The dot under the pointer (it can be clicked) and the one you just clicked while it loads */}
    {D.live && s.hoverDot && <Marker position={s.hoverDot} icon={RING} interactive={false} keyboard={false} />}
    {D.live && s.pendingDot && <Marker position={s.pendingDot} icon={RING_PENDING} interactive={false} keyboard={false} zIndexOffset={1000} />}
    {D.floodLive && <FloodToday D={D} layers={layers} theme={s.theme} alerts={s.floodAlerts} />}
    {!D.live && !D.floodLive && <SampleRaster hz={hz} layers={layers} />}
    <NumberedMarkers D={D} hz={hz} sel={s.sel} focus={s.focus} lift={lift} onSelect={act.select} />
  </>
}

export default function MapStage({ s, act, setMap }) {   // attribution is our own .attr line, so Leaflet's is off
  const { hz, mode } = s
  const modelMode = hz === 'fire' && mode === 'model', spreadMode = hz === 'fire' && mode === 'spread', floodMode = hz === 'flood' && mode === 'detect'
  return (
    <MapContainer className="lmap" ref={setMap} bounds={US} zoomControl={false} attributionControl={false} scrollWheelZoom={false} zoomSnap={0.25} zoomDelta={0.5} preferCanvas role="region" aria-label="Map of fires and fire-weather risk">
      <TileLayer key={s.theme} url={TILES[s.theme].url} maxZoom={16} />
      {spreadMode ? <SpreadPast fc={s.spFc} theme={s.theme} />
        : floodMode ? <FloodPast ex={s.fd && s.fd.examples[s.fdSel]} compare={s.fdCompare} theme={s.theme} />
        : modelMode ? <ModelTiles mSel={s.mSel} mLayers={s.mLayers} onSelectTile={act.selectTile} />
        : <FireLayers s={s} act={act} />}
    </MapContainer>
  )
}
