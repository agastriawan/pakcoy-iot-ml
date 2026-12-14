"""Adapter dataset Kaggle -> format dataset berlabel (khusus LATIHAN menulis kode training).

Dataset Kaggle berbeda-beda nama kolomnya, jadi pemetaan kolom diberikan lewat argumen.
Model hasil data Kaggle TIDAK dipakai untuk uji pot; model akhir dilatih dari data pot sendiri.

Contoh (sesuaikan nama kolom dengan dataset yang diunduh):
    python kaggle_adapter.py --input data/kaggle/irrigation.csv \
        --soil "Soil Moisture" --temp "Temperature" --hum "Air Humidity" \
        --label "Pump Data" --positive 1 --time "Time" \
        --out data/labeled/kaggle_labeled.csv

    # Soil dalam ADC mentah:   --soil-adc-dry 3000 --soil-adc-wet 1300
    # Soil dalam pecahan 0-1:  --soil-scale 100
    # Tanpa kolom label:       label dibuat dari aturan soil < 60%
    # Tanpa kolom waktu:       --hour "Hour"  atau  --hour-default 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import OUTPUT_COLUMNS, SOIL_THRESHOLD_PCT
from prepare_data import clean


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/labeled/kaggle_labeled.csv"))
    ap.add_argument("--soil", required=True)
    ap.add_argument("--temp", required=True)
    ap.add_argument("--hum", required=True)
    ap.add_argument("--label", help="kolom label siram (opsional)")
    ap.add_argument("--positive", default="1", help="nilai label yang berarti siram, mis. 1 / ON")
    ap.add_argument("--time", help="kolom tanggal-waktu")
    ap.add_argument("--hour", help="kolom jam 0-23")
    ap.add_argument("--hour-default", type=int, help="pakai jam tetap bila tidak ada kolom waktu")
    ap.add_argument("--soil-scale", type=float, default=1.0)
    ap.add_argument("--soil-adc-dry", type=float)
    ap.add_argument("--soil-adc-wet", type=float)
    ap.add_argument("--threshold", type=float, default=SOIL_THRESHOLD_PCT)
    args = ap.parse_args()

    src = pd.read_csv(args.input)
    soil = pd.to_numeric(src[args.soil], errors="coerce")
    if args.soil_adc_dry is not None and args.soil_adc_wet is not None:
        if args.soil_adc_dry == args.soil_adc_wet:
            raise SystemExit("Nilai --soil-adc-dry dan --soil-adc-wet tidak boleh sama.")
        soil = ((args.soil_adc_dry - soil) * 100.0 / (args.soil_adc_dry - args.soil_adc_wet)).clip(0, 100)
    else:
        soil = soil * args.soil_scale

    if args.time:
        t = pd.to_datetime(src[args.time], errors="coerce")
        hour, ts = t.dt.hour, t.dt.strftime("%Y-%m-%d %H:%M:%S")
    elif args.hour:
        hour, ts = pd.to_numeric(src[args.hour], errors="coerce"), pd.Series(range(len(src))).astype(str)
    elif args.hour_default is not None:
        hour, ts = pd.Series(args.hour_default, index=src.index), pd.Series(range(len(src))).astype(str)
    else:
        raise SystemExit("Butuh --time, --hour, atau --hour-default (fitur jam dipakai model).")

    df = pd.DataFrame({
        "timestamp": ts.values,
        "pot": "kaggle",
        "soil": soil.values,
        "temp": pd.to_numeric(src[args.temp], errors="coerce").values,
        "hum": pd.to_numeric(src[args.hum], errors="coerce").values,
        "hour": hour.values,
    })
    if args.label:
        df["label"] = (src[args.label].astype(str).str.strip() == str(args.positive)).astype(int).values
    df, stats = clean(df)  # label ikut terbawa saat baris dibuang
    df["label_rule"] = (df["soil"] < args.threshold).astype(int)
    if not args.label:
        df["label"] = df["label_rule"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[OUTPUT_COLUMNS].to_csv(args.out, index=False)
    print(stats)
    print(f"siram (1) / tidak (0): {int(df['label'].sum())} / {int((df['label'] == 0).sum())}")
    print(f"Tersimpan: {args.out}")


if __name__ == "__main__":
    main()
