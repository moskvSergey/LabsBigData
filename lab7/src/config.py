"""ЛР-7. Конфигурация эксперимента: пути, версии, константы.

Всё, что может отличаться между запусками (seed, размер среза, батч),
собрано здесь, чтобы ноутбук и тесты использовали одни и те же значения.
"""

from __future__ import annotations

import os

# --- воспроизводимость ---
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

# --- пути ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
CLIP_DIR = os.path.join(DATA_DIR, "clips")      # скачанные wav (в git не попадают)
WORK_DIR = os.path.join(ROOT, "work")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
LANCEDB_DIR = os.path.join(WORK_DIR, "lancedb_data")
FIGURES_DIR = os.path.join(WORK_DIR, "figures")
MANIFEST_PATH = os.path.join(WORK_DIR, "dataset_manifest.json")

for _path in (DATA_DIR, CLIP_DIR, WORK_DIR, CACHE_DIR, FIGURES_DIR):
    os.makedirs(_path, exist_ok=True)

# --- медиа ---
AUDIO_SAMPLING_RATE = 48_000        # нативная частота UrbanSound8K
CLIP_DURATION_SEC = 4.0             # длительность клипа в датасете
AUDIO_DURATION_SEC = 4.0            # приводим все клипы к одной длине

# --- энкодер ---
# Вариант 8 по таблице задания — аудио-датасет UrbanSound8K, поэтому
# энкодер берём аудио-текстовый (CLAP), а не визуальный CLIP:
# он даёт ту же функциональность (вектор + сопоставление с текстовым запросом).
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"
EMBEDDING_DIM = 512
EMBED_BATCH_SIZE = 16

# --- срез данных ---
# Полный UrbanSound8K — 8732 клипа. Для интерактивного прогона на CPU
# берём стратифицированный срез; N_MAX=0 означает «весь датасет».
N_MAX = int(os.environ.get("LAB7_N_MAX", "0"))
MIN_PER_CLASS = 40

# --- целевая задача ---
# Бизнес-сценарий: автомодерация/поиск в аудиокаталоге. Целевой признак —
# «звук требует внимания оператора» (сирена, выстрел, сигнал, детский крик).
# Так из 10 классов получается осмысленная бинарная задача.
TARGET_COLUMN = "is_alert"

# Соответствие classID -> понятное имя класса UrbanSound8K и целевая метка.
URBANSOUND_CLASSES = {
    0: ("air_conditioner", False),
    1: ("car_horn", True),
    2: ("children_playing", True),
    3: ("dog_bark", False),
    4: ("drilling", False),
    5: ("engine_idling", False),
    6: ("gun_shot", True),
    7: ("jackhammer", False),
    8: ("siren", True),
    9: ("street_music", False),
}

TABULAR_COLUMNS = [
    "duration_sec",
    "rms_mean",
    "rms_std",
    "zcr_mean",
    "centroid_mean",
    "bandwidth_mean",
    "rolloff_mean",
    "fold",
]

AUDIO_COLUMNS = [f"a_{i}" for i in range(EMBEDDING_DIM)]
TABLE_COLUMNS = f"t_{EMBEDDING_DIM}"      # имя таблицы в LanceDB

# --- поиск ---
TOP_K = 5
N_QUERIES = 30
