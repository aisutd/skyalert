// Turns /api/floods (NOAA river gauges at action stage or above, backend/flood_live.py) into the data the Flood view
// shows, in the same shape as the fire data (lib/live.js) and the old flood sample (lib/sample.js)

export const CATEGORY = ['', 'Action stage', 'Minor flooding', 'Moderate flooding', 'Major flooding']   // NWS flood categories, by risk level 1-4
const LIST = 12                                                   // the list and the numbered markers show the worst 12; the map shows every gauge as a dot
const CENTER = [39.5, -98.35]                                     // middle of the contiguous US, for the "no flooding" placeholder

const f1 = (v) => Math.round(v * 10) / 10
const ft = (v) => (v == null ? '—' : `${f1(v)}`)
export const signedFt = (v) => (typeof v !== 'number' ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(1)} ft`)
const timeOf = (iso) => new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })

function measOf(g) {                                              // the four tiles under the map for one gauge
  const st = g.flood_stages, rise = g.past.length > 1 ? g.past[g.past.length - 1] - g.past[0] : null
  return [
    { l: 'Water level', v: ft(g.stage), u: 'ft', s: rise == null ? `Read ${timeOf(g.observed_at)}` : `${rise >= 0 ? 'Up' : 'Down'} ${Math.abs(f1(rise))} ft in 24 h` },
    { l: 'Flood stage', v: ft(st.minor ?? st.action), u: 'ft', s: [st.moderate != null && `moderate ${st.moderate}`, st.major != null && `major ${st.major}`].filter(Boolean).join(', ') || (st.minor == null ? 'Action stage shown' : 'Minor flooding starts here') },
    { l: 'Forecast crest', v: g.crest ? ft(g.crest.stage) : '—', u: g.crest ? 'ft' : '', s: g.crest ? timeOf(g.crest.at) : 'No NOAA forecast here' },
    { l: 'Flow', v: g.flow_kcfs == null ? '—' : `${Math.round(g.flow_kcfs * 1000).toLocaleString('en-US')}`, u: g.flow_kcfs == null ? '' : 'ft³/s', s: g.flow_kcfs == null ? 'Not measured here' : 'Water passing the gauge' },
  ]
}

function seriesOf(g) {                                            // river level, 24 h back (observed) and 24 h ahead (NOAA forecast)
  const st = g.flood_stages, line = st.minor ?? st.action
  const all = [...g.past, ...g.ahead, ...(line != null ? [line] : [])]
  if (!all.length) return { name: 'River level at this gauge', live: true, obs: [], pred: [], max: 1 }
  const lo = Math.min(...all), hi = Math.max(...all), pad = Math.max(0.5, (hi - lo) * 0.15)
  return { name: `River level at this gauge (ft)${line != null ? `, line at flood stage ${line} ft` : ''}`, live: true, slots: 49,   // 24 h back, now, 24 h ahead
    obs: g.past.length ? g.past : [g.stage ?? lo], pred: g.ahead, min: lo - pad, max: hi + pad, threshold: line ?? hi + pad }
}

function toItem(g) {
  const st = g.flood_stages, line = st.minor ?? st.action
  const above = g.stage != null && line != null ? f1(g.stage - line) : '—'
  const fc = g.category.forecast in { action: 1, minor: 1, moderate: 1, major: 1 } && g.category.forecast !== g.category.observed ? `; forecast: ${g.category.forecast} flooding` : ''
  return {
    id: g.id, name: `${g.name}, ${g.state}`, risk: g.level, prob: above, conf: 0,
    metric: CATEGORY[g.level], evidence: `Gauge ${g.id}${g.county ? `, ${g.county} County` : ''}`,
    window: `Reading ${timeOf(g.observed_at)} (your time)${fc}`,
    latlng: [g.lat, g.lon], meas: measOf(g), series: seriesOf(g), gauge: g,
  }
}

export function buildFloodLive(d) {
  const top = d.gauges[0]
  const items = d.gauges.length ? d.gauges.slice(0, LIST).map(toItem) : [{
    id: '—', name: 'No rivers flooding at gauges', risk: 1, prob: '—', conf: 0, metric: '—', evidence: '—', none: true,
    window: `Checked ${timeOf(d.updated)}`, latlng: CENTER, meas: ['Water level', 'Flood stage', 'Forecast crest', 'Flow'].map((l) => ({ l, v: '—', u: '', s: '' })),
    series: { name: 'River level', live: true, obs: [], pred: [], max: 1 },
  }]
  const first = items[0]
  return {
    key: 'flood', floodLive: true, unit: 'ft', count: d.gauges.length, reporting: d.reporting, items, gauges: d.gauges,
    region: 'United States', window: 'Now', model: 'NOAA river gauges and NWS flood alerts',
    headline: top ? `${CATEGORY[top.level]} at ${first.name}` : `No river gauges at action stage or above, out of ${d.reporting.toLocaleString('en-US')} reporting`,
    topName: top ? first.name : null,                             // the title: just the river and place, state (like fire's place name)
    risk: first.risk, prob: first.prob,
    probLabel: 'Feet above flood stage at the river gauge (negative: still below it)', regionLabel: 'above flood stage',
    metricName: 'NWS flood category', listTitle: 'Rivers at action stage or above, worst first',
    layers: { observed: 'River gauges, action stage or above', predicted: 'NWS flood warnings and watches', context: '' },
  }
}
