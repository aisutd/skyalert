"""Compare each saved flood result with the real flood, for the dashboard's map.

For every result the dashboard shows (flood/examples/*/ and data/flood/results/*/), this downloads that tile's
real flood map, validity mask and radar image from GEOID-Flood (just those files, about 4 MB, by range request from the dataset's tar shards),
lays the model's flood polygons over it, and writes flood/truth/<sample_id>.geojson with three kinds of area:
  hit    flooded, and the model said flood
  miss   flooded, but the model missed it
  false  the model said flood, but it was dry
Only pixels the evaluation scores count: labelled, with usable radar (as flood/data.py reads them).

    python -m demos.flood_truth

The model's side is its saved polygons (simplified to 10 m, specks under 25 pixels dropped by flood/predict.py),
not its raw pixels, so the areas differ slightly from the evaluation report's per-tile scores.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import rasterio
import shapely.geometry
from huggingface_hub import hf_hub_download
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_geom

from flood import geoid
from flood.contract import FLOOD, IGNORE
from flood.data import read_radar

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIRS = [ROOT / "flood" / "examples", ROOT / "data" / "flood" / "results"]
OUT = ROOT / "flood" / "truth"
MIN_PX = 25                                                       # same speck size flood/predict.py drops


def layer_file(sample_id, layer, shards):                         # download just this tile's label, validity mask or post-event radar from its shard
    name = f"/{layer}/{sample_id}_s1grd_post_" if layer == "s1grd" else f"/{layer}/{sample_id}_{layer}.tif"
    for s in shards:
        for m in s["members"]:
            if name in m:
                dest = geoid.OUT / m
                if not dest.exists():
                    geoid.fetch_members(s["path"], [m])
                return dest
    raise SystemExit(f"{sample_id}: no {layer} in GEOID-Flood {geoid.REVISION}")


def polygons(mask, transform, crs, px):                           # one class's area as WGS84 polygons, 10 m simplified
    out = []
    for geom, _ in shapes(mask.astype("uint8"), mask=mask, transform=transform):
        shp = shapely.geometry.shape(geom)
        if shp.area / (px * px) >= MIN_PX:
            out.append(transform_geom(crs, "EPSG:4326", shapely.geometry.mapping(shp.simplify(px, preserve_topology=True)), precision=6))
    return out


def main():
    shards = json.load(gzip.open(hf_hub_download(geoid.REPO, "shard_index.json.gz", repo_type="dataset", revision=geoid.REVISION, local_dir=geoid.OUT / "_meta")))["shards"]
    OUT.mkdir(exist_ok=True)
    for root in RESULT_DIRS:
        for rj in sorted(root.glob("*/result.json")):
            r = json.loads(rj.read_text())
            sid = next((i.split(":", 1)[1] for i in r.get("input_ids", []) if i.startswith("GEOID-Flood")), None)
            if r.get("hazard") != "flood" or not sid or not (rj.parent / "flood.geojson").exists():
                continue
            with rasterio.open(layer_file(sid, "label", shards)) as f:
                y, tf, crs, px = f.read(1), f.transform, f.crs, abs(f.transform.a)
            with rasterio.open(layer_file(sid, "validity", shards)) as f:
                usable = f.read(1) == 1
            x, _, _ = read_radar(layer_file(sid, "s1grd", shards), usable)
            usable &= np.isfinite(x).all(0)                       # usable radar here: the evaluation only scores these pixels (flood/data.py)
            model = json.loads((rj.parent / "flood.geojson").read_text())["features"]
            pred = rasterize(((transform_geom("EPSG:4326", crs, ft["geometry"]), 1) for ft in model), out_shape=y.shape, transform=tf, dtype="uint8").astype(bool) if model else np.zeros(y.shape, bool)
            known = (y != IGNORE) & usable
            truth = (y == FLOOD) & known
            parts = {"hit": pred & truth, "miss": truth & ~pred, "false": pred & ~truth & known}   # only where the truth is known
            km2 = {k: round(float(v.sum()) * px * px / 1e6, 2) for k, v in parts.items()}
            feats = [{"type": "Feature", "properties": {"kind": k}, "geometry": g} for k, v in parts.items() for g in polygons(v, tf, crs, px)]
            (OUT / f"{sid}.geojson").write_text(json.dumps({"type": "FeatureCollection", "km2": km2, "features": feats}))
            print(f"{sid}: hit {km2['hit']} km², missed {km2['miss']} km², false alarm {km2['false']} km² -> {OUT / f'{sid}.geojson'}")


if __name__ == "__main__":
    main()
