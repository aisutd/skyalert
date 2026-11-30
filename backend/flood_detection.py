"""Flood detection results for the dashboard: the flood U-Net (flood/, T5) on past floods it never trained on.

The model needs a Sentinel-1 radar image, which the dashboard doesn't download, so the map shows saved results:
  - flood/examples/<sample>/          committed with the model (one test flood, made by the model's author)
  - data/flood/results/<anything>/    made here by `python -m flood.predict` once the weights are in data/flood/bundles/
Each holds result.json + flood.geojson (flood/predict.py's result contract). Scores come from the model's
evaluation report (flood/examples/evaluation/report.json), per tile and pooled over all held-out floods.
"""
import csv
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIRS = [ROOT / "flood" / "examples", ROOT / "data" / "flood" / "results"]   # committed examples first, then ones made here
REPORT = ROOT / "flood" / "examples" / "evaluation" / "report.json"
BUNDLE = ROOT / "flood" / "examples" / "evaluation" / "bundle.json"   # the model card: data, training and decision rule
MANIFEST = next((p for p in (ROOT / "flood" / "examples" / "manifest_v2.csv", ROOT / "flood" / "examples" / "manifest.csv") if p.exists()), ROOT / "flood" / "examples" / "manifest_v2.csv")   # v2 (Nov 19) renamed it
BUNDLES = ROOT / "data" / "flood" / "bundles"
TRUTH = ROOT / "flood" / "truth"                                  # model vs the real flood, per tile (python -m demos.flood_truth)


def model_status():
    """Whether the weights are here, so new floods can be run (the saved results show either way)."""
    found = sorted(p.name for p in BUNDLES.glob("flood-unet-*") if (p / "bundle.json").exists() and (p / "weights.pt").exists())
    return {"weights_ready": bool(found), "bundle": found[-1] if found else None}


@lru_cache(maxsize=1)
def _report():
    return json.loads(REPORT.read_text()) if REPORT.exists() else None


@lru_cache(maxsize=1)
def _places():                                                    # sample_id -> countries, from the dataset manifest
    if not MANIFEST.exists():
        return {}
    with MANIFEST.open(newline="") as f:
        return {r["sample_id"]: {"countries": r["countries"], "event_time_utc": r["event_time_utc"], "split": r["split"]} for r in csv.DictReader(f)}


def _tile_scores(sample_id):                                      # this tile's scores from the evaluation report, if it was scored
    rep = _report()
    if not rep:
        return None
    for split, block in rep["splits"].items():
        for t in block["methods"]["chosen"]["per_tile"]:
            if t["sample_id"] == sample_id:
                true_px, pred_px, iou = t["flood_px_true"], t["flood_px_pred"], t["flood_iou"]
                hit = iou * (true_px + pred_px) / (1 + iou) if true_px + pred_px else 0   # overlap pixels, from IoU = hit / (true + pred - hit)
                return {"split": split, "iou": iou, "precision": hit / pred_px if pred_px else None, "recall": hit / true_px if true_px else None,
                        "true_km2": round(true_px / 1e4, 2), "pred_km2": round(pred_px / 1e4, 2)}   # 10 m pixels: 10,000 per km²
    return None


def _summary():                                                   # pooled scores on all held-out floods, model vs a tuned radar threshold
    rep = _report()
    if not rep:
        return None
    out = {"model_version": rep["bundle"] if isinstance(rep["bundle"], str) else rep["bundle"].get("model_version"), "splits": {}}
    for split, block in rep["splits"].items():
        m = block["methods"]
        p = m["chosen"]["pooled"]
        out["splits"][split] = {"description": block["description"], "tiles": m["chosen"]["tiles"], "events": m["chosen"]["events"],
                                "iou": p["flood_iou"], "precision": p["flood_precision"], "recall": p["flood_recall"],
                                "threshold_iou": (m.get("baseline") or m.get("threshold"))["pooled"]["flood_iou"], "area_km2": m["chosen"]["area_km2"],
                                "dry_alarms": m["chosen"]["dry_scenes"], "permwater_called_flood": p.get("permwater_called_flood")}
    b = json.loads(BUNDLE.read_text()) if BUNDLE.exists() else {}   # how it was trained, for the "Model results" dialog
    if b:
        out["training"] = {"dataset": b.get("dataset"), "sensor": b.get("input_schema", {}).get("sensor"), "pass": b.get("input_schema", {}).get("pass"),
                           "train_tiles": b.get("train_tiles"), "train_events": len(b.get("train_events") or []), "val_tiles": b.get("val_tiles"), "val_events": len(b.get("val_events") or []),   # the bundle lists the event IDs; the UI needs counts
                           "epoch": b.get("training", {}).get("selected_epoch"), "minutes": round(b.get("training", {}).get("seconds", 0) / 60), "decision": b.get("decision"),
                           "created_utc": b.get("created_utc")}
    return out


def _examples():
    found = {}
    for root in RESULT_DIRS:
        for rj in sorted(root.glob("*/result.json")):
            r = json.loads(rj.read_text())
            if r.get("hazard") != "flood" or r.get("availability_status") != "available" or not (rj.parent / "flood.geojson").exists():
                continue
            sid = next((i.split(":", 1)[1] for i in r["input_ids"] if i.startswith("GEOID-Flood")), rj.parent.name)
            if sid in found:
                continue                                          # the committed copy wins over a re-run of the same tile
            place = _places().get(sid, {})
            found[sid] = {"id": sid, "dir": rj.parent, "countries": place.get("countries"), "event": sid.split("-")[0],
                          "acquired_utc": r["acquisition_time_utc"], "bounds": r["geometry"]["bounds_wgs84"],
                          "flood_km2": r["flood_area_km2"], "permanent_water_km2": r.get("permanent_water_area_km2"),
                          "valid_coverage": r["valid_coverage"], "model_version": r["model_version"], "scores": _tile_scores(sid),
                          "compare_km2": _compare_km2(sid)}
    return found


def _compare_km2(sample_id):                                      # hit / missed / false-alarm areas, when the comparison has been made
    p = TRUTH / f"{sample_id}.geojson"
    return json.loads(p.read_text()).get("km2") if p.exists() else None


def listing():
    ex = _examples()
    return {"status": "ok", **model_status(), "summary": _summary(),
            "examples": [{k: v for k, v in e.items() if k != "dir"} for e in ex.values()]}


def geojson_path(sample_id):
    e = _examples().get(sample_id)
    return e["dir"] / "flood.geojson" if e else None


def truth_path(sample_id):
    p = TRUTH / f"{sample_id}.geojson"
    return p if sample_id in _examples() and p.exists() else None
