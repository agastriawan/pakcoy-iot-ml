"""Uji asap (smoke test) pipeline ML memakai data PALSU berformat log microSD.

Data palsu ini HANYA untuk memastikan kode berjalan dari awal sampai akhir.
Jangan dipakai untuk melatih model yang ditanam ke ESP32.

    python tests/smoke_test.py            # dari folder ml/
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent.parent


def make_fake_logs(raw_dir: Path, days: int = 4, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    start = 1_798_761_600  # 2027-01-01 00:00 UTC
    soil_a, soil_m = 75.0, 75.0
    for d in range(days):
        rows = []
        for i in range(288):
            ts = start + d * 86400 + i * 300
            hour = (ts // 3600 + 7) % 24
            temp = 27 + 5 * np.sin((hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 0.5)
            hum = 80 - 15 * np.sin((hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 2)
            dry_rate = 0.12 + 0.06 * max(0, temp - 26) / 6
            soil_a -= dry_rate + rng.normal(0, 0.02)
            soil_m -= dry_rate + rng.normal(0, 0.02)
            pump = soil_a < 60
            if pump:
                soil_a = 80 + rng.normal(0, 1)
            if hour == 7 and i % 12 == 0:
                soil_m = 85 + rng.normal(0, 1)
            rows.append({
                "timestamp": ts, "local_time": "",
                "soil_auto": round(soil_a + rng.normal(0, 0.5), 1),
                "soil_manual": round(soil_m + rng.normal(0, 0.5), 1),
                "soil_auto_adc": int(3000 - soil_a * 17), "soil_manual_adc": int(3000 - soil_m * 17),
                "temp": round(temp, 1), "hum": round(hum, 1), "tank_ok": 1,
                "prediction": int(pump), "pump_on": int(pump), "volume_ml": 30.0 if pump else 0.0,
                "source": "cycle", "note": "", "sent": 1,
            })
        pd.DataFrame(rows).to_csv(raw_dir / f"2027010{d + 1}.csv", index=False)


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ML_DIR, check=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw, out = tmp / "raw", tmp / "out"
        raw.mkdir()
        make_fake_logs(raw)
        labeled = tmp / "labeled.csv"
        run([sys.executable, "prepare_data.py", "--raw", str(raw), "--out", str(labeled),
             "--corrections", str(tmp / "none.csv")])
        run([sys.executable, "train_rf.py", "--data", str(labeled), "--out", str(out)])
        expected = ["metrics.json", "metrics.md", "confusion_matrix.png", "feature_importance.png",
                    "model_rf.h", "test_vectors.h", "model.joblib", "cv_results.csv"]
        missing = [f for f in expected if not (out / f).exists()]
        assert not missing, f"output hilang: {missing}"
        if len(sys.argv) > 1:  # opsional: simpan hasil untuk uji kompilasi firmware
            dest = Path(sys.argv[1])
            dest.mkdir(parents=True, exist_ok=True)
            for f in expected:
                (dest / f).write_bytes((out / f).read_bytes())
        print("\nSMOKE TEST LULUS")


if __name__ == "__main__":
    main()
