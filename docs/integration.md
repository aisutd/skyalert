# Integration

**Flow:** FIRMS → fetch → clean → API → React map


## Application architecture and product coverage

The dashboard is a **React + React Leaflet** frontend. It requests JSON from the **FastAPI** service in `backend/dashboard.py`; Vite proxies frontend `/api` requests to `http://127.0.0.1:8000` during development. The flow below describes the live fire-detection path, not every product.

SkyAlert presents four product areas:

- **Live Fire Monitoring:** live NASA FIRMS detections flow through fetch and cleaning into `/api/fires`, then appear on the React Leaflet map.
- **Fire Detection Model:** historical Landsat-8 model demonstrations/results are available; this guide does not claim a continuously running live inference endpoint.
- **Fire Spread Forecasting:** `/api/spread-forecast` uses the v2 model when its required input data and model assets are available. If inputs are unavailable, the API reports that state instead of presenting a false forecast.
- **Flood Monitoring:** currently represented by frontend sample data; this guide does not describe a live flood ingestion pipeline or production flood API.

For the current endpoint inventory and external-provider details, see [APIS.md](../APIS.md). For installation and launch commands, see [README.md](../README.md).

Code below is shortened from the linked source files, with only brief comments included. Imports, constants, and map helpers are defined in those files.

## Fetch · [main.py](../main.py)

```python
def fetch_fires():
    frames, errors = [], []
    # Continue if one FIRMS source is unavailable.
    for source in FIRMS_SOURCES:
        try:
            frames.append(fetch_viirs(area=US_BOUNDS, days=DAY_RANGE, source=source))
        except FirmsError as error:
            errors.append(f"{source}: {error}")
    if not frames:
        raise FirmsError("Every FIRMS source failed. " + " ".join(errors))
    for message in errors:
        print(f"Skipped a FIRMS source. {message}")
    non_empty = [frame for frame in frames if len(frame)]
    raw = pd.concat(non_empty, ignore_index=True) if non_empty else frames[0]
    return clean_viirs(raw)
```

## Clean · [data_cleaning.py](../backend/data_cleaning.py)

```python
def clean_viirs(raw_df):
    df = raw_df.copy()
    n = len(df)
    # Fail early if the input is missing required FIRMS fields.
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    print(f"Rows before: {n}")

    df = df.dropna(subset=["latitude", "longitude"])
    print(f"Blank data: {n - len(df)}")
    n = len(df)
    df = df[df["latitude"].abs() <= 90]
    df = df[df["longitude"].abs() <= 180]
    print(f"Invalid locations: {n - len(df)}")
    n = len(df)

    df["acq_time"] = pd.to_numeric(df["acq_time"], errors="coerce")
    df = df[df["acq_date"].notna() & df["acq_time"].between(0, 2359)]
    df["acq_time"] = df["acq_time"].astype(int)
    print(f"Missing date or time: {n - len(df)}")
    n = len(df)

    df = df.drop_duplicates(subset=DUPLICATE_KEY, keep="first")
    print(f"Duplicate rows: {n - len(df)}")
    n = len(df)
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    print(f"Missing FRP values (rows kept): {int(df['frp'].isna().sum())}")
    print(f"Rows after: {n}")
    return df
```

## API · [dashboard.py](../backend/dashboard.py)

`get_data()` refreshes the shared cache every 10 minutes. `/api/summary` returns counts and region metadata; `/api/fires` returns detections for the frontend.

```python
def get_data():
    with _cache_lock:
        # Refresh only when empty or expired; the lock prevents duplicate fetches.
        if _cache["df"] is None or time.time() - _cache["fetched_at"] > CACHE_SECONDS:
            _cache["df"] = fetch_fires()
            _cache["fetched_at"] = time.time()
        return _cache


@app.get("/api/fires")
def fires():
    df = get_data()["df"]
    table = df[TABLE_COLUMNS].rename_axis("id").reset_index()
    # Format values for display in the frontend.
    table["confidence_label"] = table["confidence"].map(CONFIDENCE_LABELS).fillna(table["confidence"])
    hhmm = table["acq_time"].astype(int).astype(str).str.zfill(4)
    table["acq_time_utc"] = hhmm.str[:2] + ":" + hhmm.str[2:]
    return Response(table.to_json(orient="records"), media_type="application/json")
```

`summary()` also reads from `get_data()` and returns the count, region, date range, sources, day range, and fetch time.

## Map · [MapStage.jsx](../frontend/src/components/MapStage.jsx)

There is no Python `build_map()`. React Leaflet draws the map; `FireLayers` and its helper components handle detections, forecasts, and model views.

```jsx
export default function MapStage({ s, act, setMap }) {
  const { hz, mode } = s
  // Select the layer set for the active view.
  const modelMode = hz === 'fire' && mode === 'model', spreadMode = hz === 'fire' && mode === 'spread'
  return (
    <MapContainer className="lmap" ref={setMap} bounds={US} zoomControl={false} attributionControl={false} scrollWheelZoom={false} zoomSnap={0.25} zoomDelta={0.5} preferCanvas role="region" aria-label="Map of fires and fire-weather risk">
      <TileLayer key={s.theme} url={TILES[s.theme].url} maxZoom={16} />
      {spreadMode ? <SpreadPast fc={s.spFc} layers={s.spLayers} theme={s.theme} />
        : modelMode ? <ModelTiles mSel={s.mSel} mLayers={s.mLayers} onSelectTile={act.selectTile} />
        : <FireLayers s={s} act={act} />}
    </MapContainer>
  )
}
```

**Path:** `MapStage` ← `/api/fires` ← `fires()` ← `get_data()` ← `fetch_fires()` ← `clean_viirs()`
