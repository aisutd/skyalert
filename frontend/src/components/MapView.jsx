// The map view (concept 05): full-bleed map with three floating panels. Fire has a second mode, the model on a past fire.
import { forwardRef, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { MODEL, detectorTotals } from '../lib/model.js'
import { measFor, seriesFor, selHeadline, shortDay } from '../lib/live.js'
import { useMemo } from 'react'
import { SPREAD_EXAMPLES, forecastFocus, longDay, pixelKm2 } from '../lib/spreadExamples.js'
import { areaAt, burnedAt, onFrame, ownPct, paceFor, play, prepare, restart, score, seek, thrOf, toggle } from '../lib/spreadPlay.js'
import { nf, pc0 } from '../lib/format.js'
import { signedFt } from '../lib/floodLive.js'
import { AnimText, Attr, Brand, Chart, DataBadge, HazardToggle, Kind, Layers, Legend, Risk, ThemeButton } from './bits.jsx'
import { Back, Bars, Collapse } from './icons.jsx'

function TopRows({ s, act }) {                                    // brand row + toggle row, the same in both modes
  return <>
    <div className="fp1-top">
      <div data-k="brand"><Brand /></div><span className="sp" />
      <div data-k="smp"><DataBadge hz={s.hz} mode={s.mode} live={s.D.live || s.D.floodLive} /></div>
      <button type="button" className="thb dsi pc" data-act="data" aria-haspopup="dialog" aria-label="Model results" title="Model results" onClick={act.openData}><Bars /></button>
      <div data-k="thm"><ThemeButton theme={s.theme} onToggle={act.toggleTheme} /></div>
    </div>
    <div className="fp1-r2">
      <div data-k="tog"><HazardToggle hz={s.hz} onSet={act.setHz} /></div>
      <button type="button" className="cta back" data-k="cta" data-act="back" onClick={act.back}><Back />Overview</button>
    </div>
    <div className="msw pc" role="group" aria-label="What the map shows">
      {(s.hz === 'fire' ? [['live', 'Today, live'], ['spread', 'Spread, past fire']] : [['live', s.D.floodLive ? 'Today, live' : 'Sample forecast'], ['detect', 'Detection, past flood']])
        .map(([k, l]) => <button key={k} type="button" data-mode={k} aria-pressed={s.mode === k} onClick={() => act.setMode(k)}>{l}</button>)}
    </div>
  </>
}

function Gauge({ v, label, color }) {                             // a 3/4 ring with the value in the middle
  return (
    <figure className="sp-g"><svg viewBox="0 0 80 80" role="img" aria-label={`${label}: ${Math.round(v * 100)}%`}>
      <circle className="sp-g-t" cx="40" cy="40" r="32" strokeDasharray="150.8 201.1" transform="rotate(135 40 40)" />
      <circle className="sp-g-v" cx="40" cy="40" r="32" stroke={color} strokeDasharray={`${(v * 150.8).toFixed(1)} 201.1`} transform="rotate(135 40 40)" />
      <text x="40" y="46" textAnchor="middle">{Math.round(v * 100)}%</text>
    </svg><figcaption>{label}</figcaption></figure>
  )
}

function ZoomStack({ act }) {
  return (
    <div className="zm pc">
      <button type="button" data-act="zin" aria-label="Zoom in" onClick={act.zoomIn}>+</button>
      <button type="button" data-act="zout" aria-label="Zoom out" onClick={act.zoomOut}>−</button>
      <button type="button" className="zm-back" data-act="back" aria-label="Back to overview" title="Back to overview" onClick={act.back}><Collapse /></button>
    </div>
  )
}

function ExImgs({ k, i, alts, className = 'ex-imgs' }) {
  return <div className={className}>{alts.map((a, j) => <figure key={a}><img src={`/model_results/${k}_${i + 1}_${j + 1}.png`} alt={a} loading="lazy" width="300" height="300" /><figcaption>{a}</figcaption></figure>)}</div>
}
export { ExImgs }

function ModelPanels({ s, act }) {
  const R = MODEL.detector.rows, t = R[s.mSel], { L, M, F } = detectorTotals()
  const lyr = (k, label) => <label className="ly"><input type="checkbox" data-mlayer={k} checked={s.mLayers[k]} onChange={(e) => act.setMLayer(k, e.target.checked)} /><span className={`ly-g ly-${k}`} aria-hidden="true" /><span>{label}</span></label>
  return <>
    <section className="fp fp1" data-anchor=".num" aria-label="Summary">
      <div className="pbg" aria-hidden="true" />
      <TopRows s={s} act={act} />
      <h2 className="pc">Our fire detector on a wildfire in Sequoia National Forest, Aug 27, 2020</h2>
      <hr className="pc" />
      <div className="m-stats">
        <div className="pr"><div className="num mv-num"><AnimText className="fn" value={Math.round((F / L) * 100)} /><span className="pct">%</span></div><span className="pr-l" data-k="plabel">of real fire found</span></div>
        <div className="pr pc"><div className="mv-num2">{Math.round((F / M) * 100)}%</div><span className="pr-l">of its alerts were real fire</span></div>
        <div className="pr pc"><div className="mv-num2">93% · 82%</div><span className="pr-l">overall, on 3,113 unseen tiles</span></div>
      </div>
      <hr className="pc" />
      <fieldset className="lys pc"><legend className="sr-only">Map layers</legend>{lyr('sat', 'Satellite image')}{lyr('model', 'Model: fire found')}{lyr('label', 'Correct answer')}</fieldset>
    </section>
    <section className="fp fp2" data-anchor=".selp-name" aria-label="Selected tile">
      <div className="pbg" aria-hidden="true" />
      <div className="selp-top pc"><span className="kd">Fire detector · tile {s.mSel + 1}</span><span className="selp-id">{t.patch}</span></div>
      <h3 className="selp-name" data-k="selname">Caught {t.found} of {t.label} fire pixels</h3>
      <div className="m-meter pc" role="img" aria-label={`${pc0(t.found, t.label)} of real fire found`}><i style={{ width: `${(t.found / t.label) * 100}%` }} /></div>
      <ExImgs k="det" i={s.mSel} alts={['Satellite view', 'Model', 'Correct answer']} className="ex-imgs pc" />
      <dl className="selp-dl pc">
        <div><dt>Real fire found</dt><dd>{pc0(t.found, t.label)}</dd></div><div><dt>Alerts that were real</dt><dd>{pc0(t.found, t.model)}</dd></div>
        <div><dt>False alarms</dt><dd>{t.model - t.found} px</dd></div><div><dt>Missed</dt><dd>{t.label - t.found} px</dd></div>
      </dl>
      <hr className="pc" />
      <h4 className="fp-h pc">All 4 tiles, 7.7 × 7.7 km each</h4>
      <ul className="its">
        {R.map((x, i) => (
          <li key={x.patch}><button type="button" className={`it${i === s.mSel ? ' on' : ''}`} data-k={`cell-${i}`} data-msel={i} aria-pressed={i === s.mSel} onClick={() => act.selectTile(i)}>
            <span className="it-n">{i + 1}</span><span className="it-name">Tile {x.patch}<small>{x.center[0].toFixed(3)}, {x.center[1].toFixed(3)}</small></span><span /><span className="it-p">{pc0(x.found, x.label)}<small>found</small></span>
          </button></li>
        ))}
      </ul>
    </section>
    <section className="fp fp3 m-fp3" data-anchor=".mss" aria-label="Spread predictor">
      <div className="pbg" aria-hidden="true" />
      <div className="mss m-sp">
        <div className="m-sp-h"><b>Spread predictor: the next day's fire</b><span>On {MODEL.spread.test.period} fires it never saw, its forecast overlapped what burned {MODEL.spread.test.all.iou.toFixed(2)} (IoU), vs {MODEL.spread.test.all.stays.toFixed(2)} for “the fire stays where it is”; {MODEL.spread.test.growing.iou.toFixed(2)} vs {MODEL.spread.test.growing.stays.toFixed(2)} on larger, growing fires.</span></div>
        <button type="button" className="cta m-sp-go" onClick={() => act.setMode('spread')}>See it on a past fire, next to what burned</button>
      </div>
    </section>
    <ZoomStack act={act} />
    <Attr cls="mv-attr" hz={s.hz} mode={s.mode} live={s.D.live || s.D.floodLive} theme={s.theme} />
  </>
}

function ForecastBox({ fc, onZoom }) {                     // the spread model's forecast for the selected live fire
  const km2 = pixelKm2(fc), area = (px) => `${Math.round(px * km2)} km²`, T = MODEL.spread.test, f = fc.inputs.fire_days
  const { counts } = useMemo(() => forecastFocus(fc), [fc])        // the squares around this fire, for the key's areas
  const day = shortDay(fc.forecast_day), was = shortDay(fc.fire_day)
  return (
    <div className="fcb pc" aria-label="Spread forecast">
      <p className="fcb-h">Forecast for {day}, from fires seen {shortDay(f['t-2'])}–{shortDay(f.t)}</p>
      <ul className="fcb-k">
        <li><i className="ly-g ly-sp-forecast" aria-hidden="true" />Likely burning on {day}<b>{area(counts.likely)}</b></li>
        <li><i className="ly-g ly-sp-possible" aria-hidden="true" />Possible (≥ 15% chance)<b>{area(counts.possible)}</b></li>
        <li><i className="ly-g ly-sp-today" aria-hidden="true" />Burning on {was}<b>{area(counts.today)}</b></li>
      </ul>
      <button type="button" className="fcb-go" onClick={onZoom}>Zoom the map in on it</button>
      <p className="fcb-s">Whole 64 km area: {area(fc.forecast_pixels)} likely, {area(fc.new_fire_pixels)} new.</p>
      {fc.notes.map((n) => <p className="fcb-s fcb-note" key={n}>{n}</p>)}
      <p className="fcb-s">A guide, not a certainty: on unseen fires it overlapped what burned {T.all.iou.toFixed(2)}, vs {T.all.stays.toFixed(2)} for “fire stays put”.</p>
    </div>
  )
}

function LivePanels({ s, act }) {
  const { D, sel } = s, it = D.items[sel]
  const meas = measFor(D, sel), series = seriesFor(D, sel)
  return <>
    <section className="fp fp1" data-anchor=".num" aria-label="Summary">
      <div className="pbg" aria-hidden="true" />
      <TopRows s={s} act={act} />
      {(D.live || D.floodLive) && D.topName ? <h2 data-k="selname">{D.topName}</h2> : <h2 className="pc">{D.headline}</h2>}
      <hr className="pc" />
      <div className="fp1-row">
        <div data-k="risk"><Risk l={D.risk} cls="lg" /></div>
        <div className="pr"><div className="num mv-num"><AnimText className="fn" value={D.prob} /><span className="pct">{D.unit || '%'}</span></div><span className="pr-l" data-k="plabel">{D.regionLabel}</span></div>
        <div className="cf" data-k="conf">{D.floodLive ? <><span className="cf-n">{nf(D.count)}</span><span className="cf-l">gauges on alert</span></> : D.live ? <><span className="cf-n">{nf(D.count)}</span><span className="cf-l">fire detections</span></> : <><span className="cf-n">{D.conf}<span className="cf-u">%</span></span><span className="cf-l">model confidence</span></>}</div>
      </div>
      <hr className="pc" />
      <div data-k="layers"><Layers D={D} layers={s.layers} onLayer={act.setLayer} /></div>
    </section>
    <section className="fp fp2" data-anchor=".selp-name" aria-label="Selected cell">
      <div className="pbg" aria-hidden="true" />
      <div className="selp-top pc"><Kind D={D} it={it} /><AnimText className="selp-id" value={it.id} /></div>
      {D.live ? <h3 className="selp-name selp-head pc">{selHeadline(D, it)}</h3> : <h3 className="selp-name" data-k="selname">{it.name}</h3>}
      <div className="pc"><Risk l={it.risk} /></div>
      <dl className="selp-dl pc">
        {D.live ? <>
          <div><dt>Fire-weather index</dt><dd><AnimText className="fwi-n" value={it.fwi} /> / 100</dd></div>
          <div><dt>Model: fire {D.forecastDay ? `on ${D.forecastDay}` : 'next day'}</dt><dd>{it.pending ? 'Running the model…' : it.fc && it.fc.status === 'ok' ? `${it.prob}% within 2 km` : s.modelStatus.ready ? 'Inputs unavailable' : 'Waiting for weights'}</dd></div>
          <div><dt>{D.metricName}</dt><dd>{it.metric}</dd></div><div><dt>Evidence</dt><dd>{it.evidence}</dd></div>
        </> : D.floodLive ? <>
          <div><dt>Above flood stage</dt><dd>{signedFt(it.prob)}</dd></div><div><dt>Water level</dt><dd>{it.gauge ? `${it.gauge.stage ?? '—'} ft` : '—'}</dd></div>
          <div><dt>{D.metricName}</dt><dd>{it.metric}</dd></div><div><dt>Where</dt><dd>{it.evidence}</dd></div>
        </> : <>
          <div><dt>Probability</dt><dd>{it.prob}%</dd></div><div><dt>Confidence</dt><dd>{it.conf}%</dd></div>
          <div><dt>{D.metricName}</dt><dd>{it.metric}</dd></div><div><dt>Evidence</dt><dd>{it.evidence}</dd></div>
        </>}
      </dl>
      <p className="selp-win pc">{it.window}</p>
      {D.floodLive && it.gauge && <p className="selp-win pc"><a className="selp-link" href={it.gauge.url} target="_blank" rel="noreferrer">This gauge on NOAA's water site</a></p>}
      {D.live && it.fc && it.fc.status === 'ok' && <ForecastBox fc={it.fc} onZoom={act.zoomToForecast} />}
      {D.live && it.pending && <p className="fcb fcb-s pc" role="status">Running the spread model on this fire. Its forecast appears here in a few seconds.</p>}
      {D.live && it.reasons && it.reasons.length > 0 && <ul className="rs pc" aria-label="Why this risk level">{it.reasons.map((r, i) => <li key={i} className={`rs-${r.effect}`}>{r.text}</li>)}</ul>}
      <hr className="pc" />
      <h4 className="fp-h pc">{D.listTitle || `All cells, ${D.window.toLowerCase()}`}</h4>
      <ul className="its">
        {D.items.map((x, i) => (
          <li key={i}><button type="button" className={`it${i === sel ? ' on' : ''}`} data-k={`cell-${i}`} data-sel={i} aria-pressed={i === sel} onClick={() => act.select(i)}>
            <span className="it-n">{i + 1}</span><span className="it-name">{x.name}<small>{x.id}</small></span><Risk l={x.risk} cls="bare" /><span className="it-p">{x.pending ? '…' : D.floodLive ? signedFt(x.prob) : <>{x.prob}{D.live && !D.modelReady ? '' : '%'}</>}</span>
          </button></li>
        ))}
      </ul>
    </section>
    <section className="fp fp3" data-anchor=".mss" aria-label="Conditions">
      <div className="pbg" aria-hidden="true" />
      <div className="mss">{meas.map((m, i) => <div className="ms" data-k={`m-${i}`} key={m.l}><span className="ms-l">{m.l}</span><span className="ms-v">{m.v}<span className="ms-u">{m.u}</span></span></div>)}</div>
      <div className="fp3-c"><div className="fp3-h pc"><span>{series.name}</span><Legend D={D} /></div><div data-k="chart"><Chart series={series} layers={s.layers} w={460} h={120} pad={[10, 6, 22, 6]} bars xlabels /></div></div>
    </section>
    <ZoomStack act={act} />
    <Attr cls="mv-attr" hz={s.hz} mode={s.mode} live={D.live || D.floodLive} theme={s.theme} />
  </>
}

function SpreadPanels({ s, act }) {                              // the spread model on a past fire: forecast vs what burned
  const ex = SPREAD_EXAMPLES[s.spSel], fc = s.spFc, ok = fc && fc.status === 'ok' && fc.check
  const k = ok ? fc.check : null, km2 = ok ? pixelKm2(fc) : 0, area = (px) => `${Math.round(px * km2)} km²`
  const T = MODEL.spread.test
  const caughtPct = ok && k.new_fire_pixels ? Math.round((k.new_fire_caught_pixels / k.new_fire_pixels) * 100) : 0
  // Playback (lib/spreadPlay.js): the map and this panel follow one clock. The numbers that change every frame are
  // written straight to the page; React only redraws when the fire or the dial changes.
  const P = ok ? prepare(fc) : null, own = ok ? ownPct(P) : 26     // the model's own "sure enough" level, in percent chance of fire
  const [pct, setPct] = useState(own)
  const [real, setReal] = useState(play.actual)                    // whether the map also marks what really burned
  const R = useRef({})
  const thr = ok ? thrOf(P, pct) : 0, sc = ok ? score(P, thr) : { right: 0, caught: 0, overlap: 0, called: 0 }
  useLayoutEffect(() => { play.pct = pct }, [pct])
  useLayoutEffect(() => { if (ok) { setPct(own); play.pct = own; restart() } }, [fc])   // eslint-disable-line react-hooks/exhaustive-deps
  useLayoutEffect(() => { if (R.current.n && !R.current.n.textContent) R.current.n.textContent = ok ? Math.round(P.nToday * km2) : 0 })   // a number is there before the first frame
  useEffect(() => {
    if (!ok) return
    const top = Math.max(sc.called, P.nActual, 1), from = shortDay(fc.fire_day)
    return onFrame(() => {
      const r = R.current, t = play.t, f = areaAt(P, paceFor(P, thr), thr, t), b = burnedAt(P, t)
      if (!r.n) return
      r.n.textContent = Math.round(f * km2); r.at.textContent = t <= 0 ? from : t >= 1 ? shortDay(fc.forecast_day) : `${from} +${Math.round(t * 24)} h`
      r.f.textContent = area(f); r.fb.style.width = `${(f / top) * 100}%`; r.b.textContent = area(b); r.bb.style.width = `${(b / top) * 100}%`
      r.pp.setAttribute('aria-pressed', play.playing); r.mid.textContent = t <= 0 || t >= 1 ? '' : `+${Math.round(t * 24)} h`
      if (document.activeElement !== r.rng || play.playing) r.rng.value = Math.round(t * 1000)
    })
  }, [fc, ok, thr])                                               // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k) => (el) => { R.current[k] = el }
  return <>
    <section className="fp fp1" data-anchor="h2" aria-label="Summary">
      <div className="pbg" aria-hidden="true" />
      <TopRows s={s} act={act} />
      <h2 className="pc">Our spread model on a past fire: {ex.label}, {longDay(ex.day)}</h2>
      <hr className="pc" />
      <div className="sp-gs pc"><Gauge v={sc.right} label="Calls that burned" color="var(--fire)" /><Gauge v={sc.caught} label="Fire it caught" color="var(--sp-blue)" /><Gauge v={sc.overlap} label="Overlap" color="var(--ink)" /></div>
      <ul className="sp-key pc" aria-label="Map key">
        <li><i className="sp-k sp-k-start" aria-hidden="true" />Start day</li><li><i className="sp-k sp-k-fc" aria-hidden="true" />Forecast</li>
        <li><i className="sp-k sp-k-edge" aria-hidden="true" />New edge</li><li><label className="sp-chk"><input type="checkbox" checked={real} onChange={(e) => { play.actual = e.target.checked; setReal(e.target.checked) }} /><i className="sp-k sp-k-real" aria-hidden="true" />Really burned</label></li>
      </ul>
      <p className="sp-note pc">Hours in between are illustrative.</p>
    </section>
    <section className="fp fp2" data-anchor=".selp-name" aria-label="Selected past fire">
      <div className="pbg" aria-hidden="true" />
      <div className="selp-top pc"><span className="kd">Spread model · past fire {s.spSel + 1}</span><span className="selp-id">{ex.day}</span></div>
      <h3 className="selp-name" data-k="selname">{ok ? `Forecast ${area(k.new_fire_caught_pixels)} of ${area(k.new_fire_pixels)} of new ground` : fc && fc.status !== 'ok' ? 'Forecast unavailable' : 'Running the model…'}</h3>
      {ok && <div className="m-meter pc" role="img" aria-label={`${caughtPct}% of the new ground forecast`}><i style={{ width: `${caughtPct}%` }} /></div>}
      {ok ? (
        <dl className="selp-dl pc">
          <div><dt>Burning on the fire day</dt><dd>{area(fc.fire_today_pixels)}</dd></div><div><dt>Model: likely next day</dt><dd>{area(fc.forecast_pixels)}</dd></div>
          <div><dt>Actually burned</dt><dd>{area(k.burned_pixels)}</dd></div><div><dt>Overlap (IoU)</dt><dd>{k.model_iou.toFixed(2)} vs {k.persistence_iou.toFixed(2)}</dd></div>
        </dl>
      ) : fc && fc.status !== 'ok' ? <p className="selp-win pc">{fc.note}</p> : null}
      <p className="selp-win pc">Held-out fires where the model caught the most spread: its best cases. On larger, growing fires overall it scores {T.growing.iou.toFixed(2)} vs {T.growing.stays.toFixed(2)}.</p>
      <hr className="pc" />
      <h4 className="fp-h pc">{SPREAD_EXAMPLES.length} past fires, {T.period}</h4>
      <ul className="its">
        {SPREAD_EXAMPLES.map((x, i) => (
          <li key={x.id}><button type="button" className={`it${i === s.spSel ? ' on' : ''}`} data-k={`cell-${i}`} data-spsel={i} aria-pressed={i === s.spSel} onClick={() => act.selectSpread(i)}>
            <span className="it-n">{i + 1}</span><span className="it-name">{x.label}<small>{longDay(x.day)}</small></span><span /><span />
          </button></li>
        ))}
      </ul>
    </section>
    <section className="fp fp3 sp-fp3" data-anchor=".num" aria-label="Playback and scores">
      <div className="pbg" aria-hidden="true" />
      <div className="sp-now">
        <div className="pr"><div className="num mv-num"><span className="fn" ref={set('n')} /><span className="pct">km²</span></div><span className="pr-l" data-k="plabel">forecast to be burning</span></div>
        <span className="sp-at pc" ref={set('at')} />
      </div>
      <div className="sp-race pc">
        <div><span>Model forecast<b ref={set('f')} /></span><div className="sp-bar"><i className="sp-bar-f" ref={set('fb')} /></div></div>
        <div><span>Really burned<b ref={set('b')} /></span><div className="sp-bar"><i className="sp-bar-b" ref={set('bb')} /></div></div>
      </div>
      <div className="sp-ctl">
      <div className="sp-dial pc">
        <div className="sp-l"><span>Calls fire at this chance or more</span><b>{pct}%</b></div>
        <input type="range" min="5" max="90" step="1" value={pct} disabled={!ok} aria-label="Chance of fire at which the model calls it" onChange={(e) => setPct(+e.target.value)} />
        <div className="sp-l"><span>Eager</span><button type="button" className="sp-own" disabled={pct === own} onClick={() => setPct(own)}>Model’s own setting</button><span>Cautious</span></div>
      </div>
      <div className="sp-tp pc">
        <button type="button" className="sp-pp" ref={set('pp')} aria-label="Play or pause" aria-pressed={play.playing} onClick={toggle}>
          <svg className="i-pause" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2" width="4" height="12" rx="1" /><rect x="9" y="2" width="4" height="12" rx="1" /></svg>
          <svg className="i-play" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11a.6.6 0 0 0 .9.5l9-5.5a.6.6 0 0 0 0-1l-9-5.5a.6.6 0 0 0-.9.5z" /></svg>
        </button>
        <div className="sp-tl">
          <input type="range" min="0" max="1000" defaultValue="0" ref={set('rng')} disabled={!ok} aria-label="Time between the start day and the next day" onInput={(e) => seek(e.target.value / 1000)} />
          <div className="sp-l"><span>{ok ? shortDay(fc.fire_day) : ''}</span><b ref={set('mid')} /><span>{ok ? shortDay(fc.forecast_day) : ''}</span></div>
        </div>
      </div>
      </div>
    </section>
    <ZoomStack act={act} />
    <Attr cls="mv-attr" hz={s.hz} mode={s.mode} live={s.D.live || s.D.floodLive} theme={s.theme} />
  </>
}

const fullDay = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' })
const km = (v) => `${v < 10 ? v.toFixed(1) : Math.round(v)} km²`

function FloodPanels({ s, act }) {                               // the flood detector (flood/) on past floods it never trained on: saved results
  const d = s.fd, ex = d && d.examples[s.fdSel], sc = ex && ex.scores, sum = d && d.summary
  const T = sum && sum.splits.test, H = sum && sum.splits.heldout
  const place = ex ? ex.countries || ex.event : ''
  const cmp = ex && s.fdCompare ? ex.compare_km2 : null              // right / missed / false alarm areas
  const top = ex ? Math.max(ex.flood_km2, sc ? sc.true_km2 : 0, 1) : 1
  return <>
    <section className="fp fp1" data-anchor="h2" aria-label="Summary">
      <div className="pbg" aria-hidden="true" />
      <TopRows s={s} act={act} />
      <h2 className="pc">{ex ? `Our flood detector on a past flood: ${place}, ${fullDay(ex.acquired_utc)}` : d ? 'No saved flood results yet' : 'Loading the flood detector…'}</h2>
      <hr className="pc" />
      {sc && <div className="sp-gs pc"><Gauge v={sc.precision} label="Calls that flooded" color="var(--flood-mid)" /><Gauge v={sc.recall} label="Flood it caught" color="var(--sp-blue)" /><Gauge v={sc.iou} label="Overlap" color="var(--ink)" /></div>}
      {ex && ex.compare_km2 && <label className="sp-chk fd-chk pc"><input type="checkbox" checked={s.fdCompare} onChange={(e) => act.setFdCompare(e.target.checked)} />Compare with the real flood</label>}
      {cmp ? (
        <ul className="sp-key fd-key pc" aria-label="Map key">
          <li><i className="sp-k" style={{ background: 'var(--fd-hit)' }} aria-hidden="true" />Right: flooded, and found<b>{km(cmp.hit)}</b></li>
          <li><i className="sp-k" style={{ background: 'var(--fd-miss)' }} aria-hidden="true" />Missed: flooded, not found<b>{km(cmp.miss)}</b></li>
          <li><i className="sp-k" style={{ background: 'var(--fd-false)' }} aria-hidden="true" />False alarm: called flood, was dry<b>{km(cmp.false)}</b></li>
        </ul>
      ) : <ul className="sp-key pc" aria-label="Map key"><li><i className="sp-k" style={{ background: 'var(--fd-hit)' }} aria-hidden="true" />Flood the model mapped</li></ul>}
      <p className="sp-note pc">Mapped from one satellite radar image taken that day: where water was then, not a forecast.{cmp ? ' Real flood: EU emergency flood maps (Copernicus).' : ''}</p>
    </section>
    <section className="fp fp2" data-anchor=".selp-name" aria-label="Selected past flood">
      <div className="pbg" aria-hidden="true" />
      <div className="selp-top pc"><span className="kd">Flood detector · past flood {s.fdSel + 1}</span><span className="selp-id">{ex ? ex.id : ''}</span></div>
      <h3 className="selp-name" data-k="selname">{ex ? (sc ? `Mapped ${km(ex.flood_km2)}; ${km(sc.true_km2)} really flooded` : `Mapped ${km(ex.flood_km2)} of flood`) : d ? d.note || 'No results' : 'Loading…'}</h3>
      {ex && (
        <dl className="selp-dl pc">
          <div><dt>Flood mapped</dt><dd>{km(ex.flood_km2)}</dd></div><div><dt>Really flooded</dt><dd>{sc ? km(sc.true_km2) : 'n/a'}</dd></div>
          <div><dt>Rivers and lakes</dt><dd>{ex.permanent_water_km2 != null ? km(ex.permanent_water_km2) : 'n/a'}</dd></div><div><dt>Image usable</dt><dd>{Math.round(ex.valid_coverage * 100)}%</dd></div>
        </dl>
      )}
      {d && !d.weights_ready && <p className="selp-win pc">The model’s weights aren’t on this computer yet, so these are its saved results. More floods appear once they’re added.</p>}
      <hr className="pc" />
      <h4 className="fp-h pc">{d ? `${d.examples.length} past flood${d.examples.length === 1 ? '' : 's'}, never seen in training` : 'Past floods'}</h4>
      <ul className="its">
        {d && d.examples.map((x, i) => (
          <li key={x.id}><button type="button" className={`it${i === s.fdSel ? ' on' : ''}`} data-k={`cell-${i}`} aria-pressed={i === s.fdSel} onClick={() => act.selectFlood(i)}>
            <span className="it-n">{i + 1}</span><span className="it-name">{x.countries || x.event}<small>{fullDay(x.acquired_utc)}</small></span><span /><span className="it-p">{x.scores ? x.scores.iou.toFixed(2) : ''}<small>{x.scores ? 'overlap' : ''}</small></span>
          </button></li>
        ))}
      </ul>
    </section>
    <section className="fp fp3 sp-fp3 fd-fp3" data-anchor=".num" aria-label="Scores">
      <div className="pbg" aria-hidden="true" />
      <div className="sp-now">
        <div className="pr"><div className="num mv-num"><AnimText className="fn" value={ex ? Math.round(ex.flood_km2) : 0} /><span className="pct">km²</span></div><span className="pr-l" data-k="plabel">flood mapped</span></div>
      </div>
      <div className="sp-race pc">
        <div><span>Model mapped<b>{ex ? km(ex.flood_km2) : ''}</b></span><div className="sp-bar"><i className="fd-bar-m" style={{ width: `${ex ? (ex.flood_km2 / top) * 100 : 0}%` }} /></div></div>
        <div><span>Really flooded<b>{sc ? km(sc.true_km2) : ''}</b></span><div className="sp-bar"><i className="sp-bar-b" style={{ width: `${sc ? (sc.true_km2 / top) * 100 : 0}%` }} /></div></div>
      </div>
      {T && H && (
        <div className="fd-all pc">
          <b>On all unseen floods (model v2)</b>
          <span>Finds {Math.round(T.recall * 100)}% of the flooding on {T.events} older floods and {Math.round(H.recall * 100)}% on {H.events} from 2026. Overlap {T.iou.toFixed(2)} and {H.iou.toFixed(2)}, vs {T.threshold_iou.toFixed(2)} and {H.threshold_iou.toFixed(2)} for a simple radar-brightness rule.</span>
          <span>It still over-maps: {Math.round(T.area_km2.predicted)} km² called flood where {Math.round(T.area_km2.true)} km² flooded, mostly rivers and lakes. Better than the first baseline, not a finished detector.</span>
        </div>
      )}
    </section>
    <ZoomStack act={act} />
    <Attr cls="mv-attr" hz={s.hz} mode={s.mode} live={false} theme={s.theme} />
  </>
}

const MapView = forwardRef(function MapView({ s, act }, ref) {
  const panels = s.hz === 'fire' && s.mode === 'model' ? <ModelPanels s={s} act={act} />
    : s.hz === 'fire' && s.mode === 'spread' ? <SpreadPanels s={s} act={act} />
    : s.hz === 'flood' && s.mode === 'detect' ? <FloodPanels s={s} act={act} /> : <LivePanels s={s} act={act} />
  return <main className="layer mv-layer" ref={ref} aria-label="Map view">{panels}</main>
})

export default MapView
