# SkyAlert APIs

Everything the project calls, and everything it exposes.

## Product coverage

The application presents four product areas, but they do not all have the same live-data/API status:

| Product | Current documented implementation | API coverage |
|---|---|---|
| **Live Fire Monitoring** | Live NASA FIRMS detections shown on the React + React Leaflet map. | `GET /api/fires`, `GET /api/summary`, and per-location fire context. |
| **Fire Detection Model** | Historical Landsat-8 detection results and model demonstrations. | No dedicated live inference endpoint is listed below; model-result assets are used by the UI. |
| **Fire Spread Forecasting** | Next-day spread model, when required inputs and model assets are available. | `GET /api/model-status` and `GET /api/spread-forecast`. |
| **Flood Monitoring** | Sample-data frontend experience at present. | No live flood API endpoint is currently exposed/documented here. |

**Architecture:** React + React Leaflet is the dashboard UI; FastAPI in `backend/dashboard.py` provides JSON endpoints. During local development, Vite proxies `/api` requests to the FastAPI server on port 8000. This file lists the external data providers and the API routes currently documented in the repository; it does not imply that every product has a live backend pipeline.

## External APIs (data we pull in)

| API | Used for | Key needed? | Limits / notes | Where in code |
|---|---|---|---|---|
| **NASA FIRMS** `firms.modaps.eosdis.nasa.gov/api/area/csv/` | Satellite fire detections from two VIIRS satellites (VIIRS_NOAA20_NRT and VIIRS_NOAA21_NRT; Suomi NPP stopped after 2026-11-02): location, brightness, FRP, confidence, date and time. The spread model uses NOAA-20 only, as in training | Yes, `FIRMS_MAP_KEY` in `.env` | Free key. Too many requests returns plain-text errors instead of CSV | `backend/firms_client.py` → `fetch_viirs()` (called by `main.py` → `fetch_fires()`); `backend/spread_forecast.py` |
| **Open-Meteo** `api.open-meteo.com/v1/forecast` | Current temperature, humidity and wind; the 24 h hourly forecast; past week's rain. Feeds the weather tiles and the fire-weather index | No | Free for non-commercial use. Modeled forecast data, not a station at the fire | `backend/fire_context.py` → `fetch_weather()` |
| **gridMET** (University of Idaho THREDDS) `www.reacchpna.org/thredds/` (mirrors `thredds.northwestknowledge.net`, `tds-proxy.nkn.uidaho.edu`) | Daily weather (wind, temperature, humidity, rain, energy release component) and drought index (PDSI): the spread model's weather inputs | No | Runs about 2 days behind. Values are packed integers: unpack with each file's own scale and offset. If unreachable, the forecast notes it | `backend/gridmet.py`, `backend/gridmet_bulk.py` (training) |
| **AWS Terrain Tiles** (Terrarium) `s3.amazonaws.com/elevation-tiles-prod/terrarium/` | Elevation for the spread model | No | Public bucket; tiles cached in memory | `backend/terrain.py` |
| **OpenStreetMap Nominatim** `nominatim.openstreetmap.org/reverse` | Place name from a lat/lon, e.g. "Poinsett County, Arkansas" (each fire's name) | No | Max 1 request per second, and must send a `User-Agent`. Both are handled in `reverse_geocode()` | `backend/fire_context.py` → `reverse_geocode()` |

## Map tiles and fonts (loaded by the browser)

| Service | Used for | Where in code |
|---|---|---|
| **Esri World Street Map** `server.arcgisonline.com` | Light map background | `frontend/src/components/bits.jsx` → `TILES` |
| **Esri World Dark Gray Base** `server.arcgisonline.com` | Dark map background | `frontend/src/components/bits.jsx` → `TILES` |
| **Google Fonts** `fonts.googleapis.com` | Archivo (text and numbers), Space Grotesk (the SkyAlert wordmark), IBM Plex Mono (coordinates) | `frontend/index.html` |

## Our own API (FastAPI, `backend/dashboard.py`, port 8000)

The API is data only (JSON); all UI is in `frontend/src`. The React app reaches these through the Vite proxy (`/api` → `127.0.0.1:8000`).

| Endpoint | Returns | Used by |
|---|---|---|
| `GET /api/summary` | Detection count, region, date range | Not used by the UI right now |
| `GET /api/fires` | Every fire detection as JSON (cleaned, with ready-to-show `confidence_label` and `acq_time_utc`) | Loaded once by `App.jsx`: the map's fire dots, and the fire list (nearby detections grouped, `lib/live.js`) |
| `GET /api/fire-context?lat=&lon=` | Place name, weather and risk level for one spot | Each fire in the list |
| `GET /api/model-status` | Whether the spread model (`models/spread_v2`) can run | `frontend/src/lib/api.js`, `prototype/index.html` |
| `GET /api/spread-forecast?lat=&lon=[&day=]` | The spread model's chance of fire on the next day per 1 km pixel, for the 64 × 64 pixel area around a spot (north-up), plus `chance_near`, areas, input dates and the model's test scores. Always 200: `status` is `ok`, or `inputs_unavailable` with a `note` (e.g. NOAA-20 data missing). With a past `day`, also `actual` (what burned) and `check` (this forecast's scores) | `frontend/src/lib/api.js`, `prototype/index.html` |

## Caching

- Fire data: 10 minutes (`backend/dashboard.py`).
- Popup data (weather + place): 30 minutes, per ~1 km (`backend/fire_context.py`).
- Spread forecasts: 30 minutes per forecast area and fire day (`backend/spread_forecast.py`).

## Credits

The on-map credit strip has been removed. The data and map providers above ask for credit,
so keep them credited here (and in any public release):
NASA FIRMS, Open-Meteo, © OpenStreetMap contributors (Nominatim and map data),
Esri, Stadia Maps and OpenMapTiles, gridMET (Abatzoglou 2013, University of Idaho
Climatology Lab), and AWS Terrain Tiles (Mapzen; sources include SRTM and USGS 3DEP).
