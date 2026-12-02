"""Live US flood data for the Flood view: river gauges that are flooding now, and active flood alerts.

Used by backend/dashboard.py -> /api/floods and /api/flood-alerts. Nothing here is made up. Every value comes from:
  - NOAA National Water Prediction Service (https://water.noaa.gov): every river gauge's water level, its
    flood stages (action / minor / moderate / major) and NOAA's own river forecast
  - National Weather Service alerts (https://api.weather.gov): active flood warnings, watches and advisories
Both are free and need no key.

Which gauges are flooding comes from NOAA's river-gauge map service, asked only for gauges at action stage or above
(~60 gauges, well under a second, flood stages included). NWPS's own full gauge list is 12 MB, times out (504) and is
rate-limited (429), so it isn't used. A background thread refreshes everything every 10 minutes and the endpoints
answer from memory at once.
"""
import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from backend.fire_context import USER_AGENT

# EXTERNAL API: NOAA river gauges map service (ArcGIS). Free, no key. Layer 0: each gauge's latest reading, flood category and flood stages; layer 15: its category over NOAA's whole forecast
GAUGE_MAP_URL = "https://mapservices.weather.noaa.gov/eventdriven/rest/services/water/riv_gauges/MapServer"
# EXTERNAL API: NOAA NWPS. Free, no key. One gauge's water level over time, observed and forecast (for the chart)
GAUGES_URL = "https://api.water.noaa.gov/nwps/v1/gauges"
# EXTERNAL API: NWS alerts. Free, no key (asks for a User-Agent). Active alerts as GeoJSON
ALERTS_URL = "https://api.weather.gov/alerts/active"

WEST, EAST, SOUTH, NORTH = -125, -66, 24, 50                   # the contiguous US, like the fire data
LEVELS = {"action": 1, "minor": 2, "moderate": 3, "major": 4}   # NWS flood categories -> the UI's risk level 1-4
NOT_REPORTING = {"obs_not_current", "out_of_service"}
ALERT_EVENTS = ["Flood Warning", "Flash Flood Warning", "Flood Advisory", "Flood Watch", "Flash Flood Watch"]
REFRESH_SECONDS = 10 * 60
RETRY_SECONDS = 60                                              # sooner while there's no gauge data at all
HOURS = 24                                                      # the chart: this many hours back and ahead
ZONE_TOLERANCE = 0.01                                           # degrees (~1 km): zone outlines are simplified to this, from ~400 KB each

_state = {"gauges": None, "reporting": 0, "alerts": None, "updated": None, "error": None}
_zones = {}                                                     # zone URL -> simplified shapely shape (zones don't change)
_started = False
_start_lock = threading.Lock()


def _get(url, params=None, timeout=30):
    response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    response.raise_for_status()
    return response.json()


def _num(v):                                                    # NWPS writes "no value" as -999 or -9999
    return None if v is None or v <= -999 else v


def _when(iso):
    return dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _hourly(points, hours):
    """Water level at each of `hours` (datetimes), linearly between the readings; None outside them."""
    pts = sorted((_when(p["validTime"]), p["primary"]) for p in points if _num(p["primary"]) is not None)
    out = []
    for h in hours:
        v = None
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= h <= t1:
                v = v0 if t1 == t0 else v0 + (v1 - v0) * (h - t0).total_seconds() / (t1 - t0).total_seconds()
                break
        out.append(None if v is None else round(v, 2))
    return out


def _query(layer, where, fields="*", count=False):
    params = {"where": where, "outFields": fields, "returnGeometry": "false", "f": "json", **({"returnCountOnly": "true"} if count else {})}
    data = _get(f"{GAUGE_MAP_URL}/{layer}/query", params=params)
    if "error" in data:                                         # ArcGIS answers errors with 200
        raise ValueError(data["error"].get("message", "map service error"))
    return data["count"] if count else [f["attributes"] for f in data["features"]]


def _float(v):                                                  # the map service sends numbers as text, "" for none
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _gauge(a, forecast_category):
    """One flooding gauge with its flood stages and its water level 24 h back and 24 h ahead."""
    lid = a["gaugelid"]
    stage = _float(a["observed"])
    stages = {"action": _float(a["action"]), "minor": _float(a["flood"]), "moderate": _float(a["moderate"]), "major": _float(a["major"])}
    set_ = [v for v in stages.values() if v is not None]
    if set_ and max(set_) < 1 and (stage or 0) > 10 * max(set_):   # placeholders (e.g. Devils Lake, ND: 0.1 / 0.2 / 0.3 ft at a 50 ft lake)
        stages = {k: None for k in stages}
    flow = _safe(_get, f"{GAUGES_URL}/{lid}/stageflow") or {}   # the chart only: without it the gauge still shows
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    past = _hourly((flow.get("observed") or {}).get("data") or [], [now - dt.timedelta(hours=HOURS - i) for i in range(HOURS + 1)])
    ahead_pts = (flow.get("forecast") or {}).get("data") or []
    ahead = _hourly(ahead_pts, [now + dt.timedelta(hours=i + 1) for i in range(HOURS)])
    future = [p for p in ahead_pts if _num(p["primary"]) is not None and _when(p["validTime"]) > now]
    crest = max(future, key=lambda p: p["primary"]) if future else None
    secondary = _float(a["secvalue"])
    return {
        "id": lid, "name": f'{a["waterbody"].strip()} at {a["location"].strip()}' if (a["location"] or "").strip() else a["waterbody"].strip(), "state": a["state"], "county": None,
        "lat": a["latitude"], "lon": a["longitude"],
        "level": max(LEVELS.get(a["status"], 0), LEVELS.get(forecast_category, 0)),
        "category": {"observed": a["status"], "forecast": forecast_category},
        "stage": stage, "unit": a["units"] or "ft", "observed_at": a["obstime"].replace(" ", "T") + "Z",   # the map service's times are UTC
        "flow_kcfs": secondary if a["secunit"] == "kcfs" and secondary is not None and secondary >= 0 else None,
        "flood_stages": stages,                                 # action / minor / moderate / major, ft (None where not set)
        "crest": {"stage": crest["primary"], "at": crest["validTime"]} if crest else None,
        "past": [v for v in past if v is not None],             # hourly, oldest first, ending at the latest reading
        "ahead": [v for v in ahead if v is not None],           # hourly from the next hour, NOAA's forecast (often none)
        "url": a["url"] or f"https://water.noaa.gov/gauges/{lid.lower()}",
    }


def _refresh_gauges():
    flooding = "status in ('action', 'minor', 'moderate', 'major')"
    observed = {a["gaugelid"]: a for a in _query(0, flooding)}
    forecast = {a["gaugelid"]: a["status"] for a in _query(15, flooding, fields="gaugelid,status")}
    missing = [lid for lid in forecast if lid not in observed]  # flooding only in the forecast: get their latest reading too
    if missing:
        observed.update({a["gaugelid"]: a for a in _query(0, "gaugelid in (%s)" % ",".join(f"'{lid}'" for lid in missing))})
    reporting = _query(0, "status not in ('obs_not_current', 'out_of_service')", count=True)
    inside = [a for a in observed.values() if a["latitude"] is not None and SOUTH <= a["latitude"] <= NORTH and WEST <= a["longitude"] <= EAST]
    with ThreadPoolExecutor(8) as pool:                         # one small request per gauge, for its chart
        out = list(pool.map(lambda a: _gauge(a, forecast.get(a["gaugelid"], "no_flooding")), inside))
    def above(x):                                               # ft above flood stage; unknown ones go last within their category
        line = x["flood_stages"].get("minor") if x["flood_stages"].get("minor") is not None else x["flood_stages"].get("action")
        return x["stage"] - line if x["stage"] is not None and line is not None else float("-inf")
    out.sort(key=lambda x: (-x["level"], -above(x)))
    _state.update(gauges=out, reporting=reporting)


def _safe(fn, *args):                                           # one gauge or zone failing shouldn't lose the rest
    try:
        return fn(*args)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None


def _zone(url):
    if url not in _zones:
        geom = _get(url).get("geometry")
        _zones[url] = shape(geom).simplify(ZONE_TOLERANCE) if geom else None
    return _zones[url]


def _refresh_alerts():
    features = _get(ALERTS_URL, params={"event": ",".join(ALERT_EVENTS), "status": "actual"})["features"]
    need = sorted({z for f in features if not f["geometry"] for z in f["properties"]["affectedZones"]})
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda z: _safe(_zone, z), need))
    out = []
    for f in features:
        p = f["properties"]
        if f["geometry"]:
            geom = f["geometry"]                                # warnings come with their own outline
        else:                                                   # watches only name forecast zones: use their outlines
            parts = [_zones.get(z) for z in p["affectedZones"]]
            parts = [s for s in parts if s is not None]
            if not parts:
                continue
            geom = mapping(unary_union(parts))
        out.append({"type": "Feature", "geometry": geom, "properties": {
            "event": p["event"], "headline": p["headline"], "area": p["areaDesc"], "severity": p["severity"],
            "onset": p["onset"], "ends": p["ends"] or p["expires"],
        }})
    _state["alerts"] = {"type": "FeatureCollection", "features": out}


def refresh():
    errors = []
    for part in (_refresh_alerts, _refresh_gauges):             # alerts first: they're quick
        try:
            part()
        except (requests.RequestException, ValueError, KeyError) as error:
            errors.append(f"{part.__name__.removeprefix('_refresh_')}: {error}")
    _state.update(updated=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), error="; ".join(errors) or None)


def _loop():
    while True:
        refresh()
        time.sleep(REFRESH_SECONDS if _state["gauges"] is not None else RETRY_SECONDS)


def start():
    """Start the background refresh once (called when the server starts)."""
    global _started
    with _start_lock:
        if not _started:
            _started = True
            threading.Thread(target=_loop, name="flood-live", daemon=True).start()


def floods():
    """The flooding gauges, worst first. status: "ok", "loading" (first download still running) or "unavailable"."""
    if _state["gauges"] is None:
        return {"status": "unavailable", "note": _state["error"]} if _state["error"] else {"status": "loading"}
    return {"status": "ok", "updated": _state["updated"], "reporting": _state["reporting"], "gauges": _state["gauges"], "note": _state["error"]}


def alerts():
    """Active flood alerts as GeoJSON (empty until the first download is done)."""
    return _state["alerts"] or {"type": "FeatureCollection", "features": []}
