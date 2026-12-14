"""Konstanta bersama pipeline ML (harus sinkron dengan firmware/include/config.h)."""

# Urutan fitur WAJIB sama dengan decide() di firmware/src/main.cpp
FEATURES = ["soil", "temp", "hum", "hour"]
LABEL = "label"

# Siram bila tanah < 60% kapasitas lapang (Agronomy MDPI 2020; lihat PRD)
SOIL_THRESHOLD_PCT = 60.0

# Zona waktu WIB
TZ_OFFSET_HOURS = 7

# Rentang valid sensor
RANGES = {
    "soil": (0.0, 100.0),
    "temp": (-10.0, 60.0),
    "hum": (0.0, 100.0),
    "hour": (0, 23),
}
ADC_VALID = (100, 4000)

RANDOM_STATE = 42

# Batas ukuran model agar muat di ESP32
N_ESTIMATORS_GRID = [10, 15, 20]
MAX_DEPTH_GRID = [3, 4, 5, 6]
MIN_SAMPLES_LEAF_GRID = [1, 3, 5]

OUTPUT_COLUMNS = ["timestamp", "pot", "soil", "temp", "hum", "hour", "label_rule", "label"]
