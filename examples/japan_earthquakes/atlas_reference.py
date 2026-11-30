"""Recover the Japan film selection and independently query its latitude band."""

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

MAINSHOCK = "official20110311054624120_30"
INPUTS = {
    "events.pkl": "01eedd0de3f99ffe8468c3ee206fe197f5cfb3eeeecdb1e2bdf76bbf57163e6c",
    "jma_m35.pkl": "aaa0ba82c35c31bc15f68142e3e49a9ac02fb248431a3daeb5f8ed8dab12dca3",
}


def recover(cache, output):
    import pandas as pd

    # Load only the two identified, unmodified film inputs. The rendered film
    # filled missing depths; recover each reported value from the bulletin table.
    for name, expected in INPUTS.items():
        if hashlib.sha256((cache / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original film input fingerprint mismatch: {name}")
    film = pd.read_pickle(cache / "events.pkl")
    selected = film.loc[film.in_scope].reset_index(drop=True)
    bulletin = pd.read_pickle(cache / "jma_m35.pkl")
    eligible = bulletin[(bulletin.m1 >= 5.5) & (bulletin.t < "2025-01-01")].reset_index(drop=True)
    source = eligible.loc[selected.src_id.astype(int)].reset_index(drop=True)
    for col in ("t", "latitude", "longitude"):
        if not source[col].equals(selected[col]):
            raise ValueError(f"Bulletin and film record identity mismatch in {col}")
    output.parent.mkdir(parents=True, exist_ok=True)
    exported = selected[["id", "t", "longitude", "latitude", "mag", "src_id"]].copy()
    exported["depth"] = source.depth
    exported.rename(columns={"t": "time", "src_id": "film_source_index"}, inplace=True)
    exported.to_csv(output, index=False, lineterminator="\n")
    return {"inputs_sha256": INPUTS, "export_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "source": "JMA Seismological Bulletin, 1919–2024, film primary magnitude >= 5.5. Original land/EEZ in_scope flag from prep.py. Atlas-linked IDs and JMA origins retained.",
            "bulletin": "https://www.data.jma.go.jp/eqev/data/bulletin/hypo_e.html",
            "film_source": str(cache), "missing_depths": int(source.depth.isna().sum()), **query_band(output)}


def query_band(path):
    with sqlite3.connect(":memory:") as db, path.open(encoding="utf-8-sig", newline="") as stream:
        db.execute("CREATE TABLE events(id TEXT PRIMARY KEY, latitude REAL NOT NULL, depth REAL)")
        db.executemany("INSERT INTO events VALUES (?, ?, ?)",
                       ((r["id"], float(r["latitude"]), float(r["depth"]) if r["depth"].strip() else None)
                        for r in csv.DictReader(stream)))
        count, = db.execute("SELECT count(*) FROM events").fetchone()
        rows = db.execute("SELECT id, depth FROM events WHERE latitude >= 38 AND latitude < 39 "
                          "AND depth IS NOT NULL ORDER BY id").fetchall()
    values = dict(rows)
    deepest = max(values, key=values.get)
    result = {"catalog_events": count, "count": len(rows), "tohoku_id": MAINSHOCK,
              "tohoku_depth_km": values.get(MAINSHOCK), "deepest_id": deepest, "deepest_km": values[deepest],
              "event_ids_sha256": hashlib.sha256("\n".join(values).encode()).hexdigest()}
    if (result["count"], result["tohoku_depth_km"], result["deepest_km"]) != (231, 23.74, 489.2):
        raise ValueError(f"Atlas band mismatch: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--recover-from", type=Path, help="Original examples/.cache/japan_quakes directory")
    args = parser.parse_args()
    if args.recover_from:
        report = recover(args.recover_from, args.catalog)
        args.catalog.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        report = query_band(args.catalog)
    print(json.dumps(report, indent=2))
