"""Gabungkan log microSD / ekspor Firebase dari pot sendiri menjadi dataset berlabel.

Contoh:
    python prepare_data.py --raw data/raw --out data/labeled/dataset_labeled.csv
    python prepare_data.py --raw data/raw --dry 3050 --wet 1280       # kalibrasi ulang ADC
    python prepare_data.py --raw data/raw --corrections data/corrections.csv

Sumber yang dibaca dari folder --raw:
  * *.csv  : log harian microSD (firmware/src/sdlog.cpp)
  * *.json : ekspor Realtime Database (seluruh database atau node history)

Label awal = aturan ambang (soil < 60% KL). Koreksi manual (mis. tanaman tampak layu)
ditulis di corrections.csv agar bisa diulang:
    start_local,end_local,pot,label,reason
    2027-01-05 10:00,2027-01-05 14:00,auto,1,daun layu siang hari
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import ADC_VALID, OUTPUT_COLUMNS, RANGES, SOIL_THRESHOLD_PCT, TZ_OFFSET_HOURS


def load_sd_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_file"] = path.name
    return df


def _find_history(node):
    """Cari node 'history' di dalam ekspor JSON Firebase."""
    if isinstance(node, dict):
        if "history" in node and isinstance(node["history"], dict):
            return node["history"]
        for v in node.values():
            found = _find_history(v)
            if found is not None:
                return found
    return None


def load_firebase_json(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    history = _find_history(data)
    if history is None:
        # Anggap file sudah berupa isi node history
        history = data
    rows = []
    for key, val in history.items():
        if not isinstance(val, dict):
            continue
        row = dict(val)
        if "ts" not in row:
            try:
                row["ts"] = int(key)
            except (TypeError, ValueError):
                continue
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["timestamp"])
    df = pd.DataFrame(rows).rename(columns={"ts": "timestamp"})
    df["_file"] = path.name
    return df


def load_raw(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(raw_dir.glob("*.csv")):
        frames.append(load_sd_csv(p))
    for p in sorted(raw_dir.glob("*.json")):
        frames.append(load_firebase_json(p))
    if not frames:
        raise SystemExit(f"Tidak ada file *.csv / *.json di {raw_dir}. "
                         "Salin log microSD (folder /log) atau ekspor Firebase ke sana.")
    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise SystemExit(f"File di {raw_dir} tidak berisi baris data yang valid.")
    return combined


def adc_to_pct(adc: pd.Series, dry: int, wet: int) -> pd.Series:
    if dry == wet:
        raise SystemExit("Nilai --dry dan --wet tidak boleh sama.")
    pct = (dry - adc) * 100.0 / (dry - wet)
    pct = pct.clip(0, 100)
    pct[(adc < ADC_VALID[0]) | (adc > ADC_VALID[1])] = np.nan
    return pct


def to_long(df: pd.DataFrame, pots: list[str], dry: int | None, wet: int | None) -> pd.DataFrame:
    """Satu baris per pot per waktu: kolom soil diambil dari soil_auto / soil_manual."""
    df = df.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df[df["timestamp"] > 1_700_000_000]
    if "source" in df.columns:
        # Baris "app" adalah kejadian siram manual dari aplikasi; bacaan rutin cukup dari "cycle"
        df = df[df["source"].fillna("cycle") == "cycle"]

    local = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=TZ_OFFSET_HOURS)
    out = []
    for pot in pots:
        col, adc_col = f"soil_{pot}", f"soil_{pot}_adc"
        if col not in df.columns:
            continue
        if dry is not None and wet is not None and adc_col in df.columns:
            soil = adc_to_pct(pd.to_numeric(df[adc_col], errors="coerce"), dry, wet)
        else:
            soil = pd.to_numeric(df[col], errors="coerce")
        part = pd.DataFrame({
            "timestamp": local.dt.strftime("%Y-%m-%d %H:%M:%S"),
            "pot": pot,
            "soil": soil,
            "temp": pd.to_numeric(df["temp"], errors="coerce"),
            "hum": pd.to_numeric(df["hum"], errors="coerce"),
            "hour": local.dt.hour,
        })
        out.append(part)
    if not out:
        raise SystemExit("Kolom soil_auto / soil_manual tidak ditemukan di data mentah.")
    return pd.concat(out, ignore_index=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    df = df.dropna(subset=["soil", "temp", "hum", "hour"])
    after_na = len(df)
    mask = np.ones(len(df), dtype=bool)
    for col, (lo, hi) in RANGES.items():
        mask &= (df[col] >= lo) & (df[col] <= hi)
    df = df[mask]
    after_range = len(df)
    df = df.drop_duplicates(subset=["timestamp", "pot"]).sort_values(["timestamp", "pot"])
    stats = {
        "rows_raw": before,
        "dropped_missing": before - after_na,
        "dropped_out_of_range": after_na - after_range,
        "dropped_duplicate": after_range - len(df),
        "rows_clean": len(df),
    }
    return df.reset_index(drop=True), stats


def apply_corrections(df: pd.DataFrame, path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    corr = pd.read_csv(path)
    ts = pd.to_datetime(df["timestamp"])
    changed = 0
    for _, c in corr.iterrows():
        m = (ts >= pd.to_datetime(c["start_local"])) & (ts <= pd.to_datetime(c["end_local"]))
        pot = str(c.get("pot", "any")).strip().lower()
        if pot not in ("", "any", "nan"):
            m &= df["pot"] == pot
        changed += int((df.loc[m, "label"] != int(c["label"])).sum())
        df.loc[m, "label"] = int(c["label"])
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/labeled/dataset_labeled.csv"))
    ap.add_argument("--pots", default="auto,manual", help="pot yang dipakai sebagai sampel")
    ap.add_argument("--dry", type=int, help="ADC 0%% KL (sensor di udara) untuk kalibrasi ulang")
    ap.add_argument("--wet", type=int, help="ADC 100%% KL (24 jam setelah jenuh)")
    ap.add_argument("--threshold", type=float, default=SOIL_THRESHOLD_PCT)
    ap.add_argument("--corrections", type=Path, default=Path("data/corrections.csv"))
    args = ap.parse_args()

    raw = load_raw(args.raw)
    pots = [p.strip() for p in args.pots.split(",") if p.strip()]
    df = to_long(raw, pots, args.dry, args.wet)
    df, stats = clean(df)

    df["label_rule"] = (df["soil"] < args.threshold).astype(int)
    df["label"] = df["label_rule"]
    n_corr = apply_corrections(df, args.corrections)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[OUTPUT_COLUMNS].to_csv(args.out, index=False)

    print("Ringkasan data:")
    for k, v in stats.items():
        print(f"  {k:22s}: {v}")
    print(f"  label dikoreksi manual: {n_corr}")
    print(f"  siram (1) / tidak (0) : {int(df['label'].sum())} / {int((df['label'] == 0).sum())}")
    print(f"Tersimpan: {args.out}")


if __name__ == "__main__":
    main()
