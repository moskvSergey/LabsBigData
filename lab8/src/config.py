"""ЛР-8. Конфигурация: версии, seed, домен и гейты приёмки.

Гейты приёмки собраны в одном месте: их проверяет и ноутбук, и автотесты,
и dataset card. Порог — из задания (Часть 5).
"""

from __future__ import annotations

import os

# --- воспроизводимость ---
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
WORK_DIR = os.path.join(ROOT, "work")
NOTEBOOK_DIR = os.path.join(ROOT, "notebooks")

for _path in (DATA_DIR, WORK_DIR):
    os.makedirs(_path, exist_ok=True)

def set_seed(seed: int = SEED) -> None:
    """Фиксирует seed во всех библиотеках, влияющих на результат.

    Нужно потому, что SDV 2.2 не принимает random_state в `sample`, поэтому
    воспроизводимость обеспечивается глобальными seed'ами.
    """
    import os as _os
    import random

    import numpy as _np

    random.seed(seed)
    _np.random.seed(seed)
    _os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


# --- вариант ---
VARIANT = 8
DOMAIN = "логистика"
SCENARIO = "Публикация датасета для сообщества"
TARGET_TASK = "предсказать задержку рейса (shipments.delayed)"
TARGET_COLUMN = "delayed"

N_SHIPMENTS = int(os.environ.get("LAB8_N", "6000"))

# --- BP-1: обнаружение PII ---
# Сколько записей и какого типа внедряем, чтобы было что измерять.
PII_TYPES = ("PERSON", "PHONE_NUMBER", "LOCATION", "RU_SNILS", "RU_INN")
PII_INJECT_RATE = 0.12          # доля водителей с внедрённым PII (нужно >= 5 на тип)
PII_FIELDS = {
    "PERSON": "driver_name",
    "PHONE_NUMBER": "driver_phone",
    "LOCATION": "driver_address",
    "RU_SNILS": "driver_snils",
    "RU_INN": "driver_inn",
}

# --- Часть 2: k-anonymity ---
# Квазиидентификаторы после обобщения. Состав подобран по замеру: комбинация
# «стаж × город × права × рейтинг» при 150 водителях даёт k_min = 1 (одиночки),
# потому что классов эквивалентности больше, чем записей. Категория прав
# исключена как почти уникальная для каждого водителя — это и есть вывод Части 2.
QUASI_IDENTIFIERS = ["experience_bucket", "home_city"]
RAW_QUASI_IDENTIFIERS = ["experience_years", "license_class", "home_city", "rating"]
EXPERIENCE_RANGE = (0, 35)
RATING_RANGE = (3.0, 5.0)
K_TARGETS = (2, 5, 10)

# --- Часть 3: синтез ---
SDV_GENERATORS = ("gaussian_copula", "ctgan")
CTGAN_EPOCHS = int(os.environ.get("LAB8_CTGAN_EPOCHS", "30"))
CTGAN_BATCH_SIZE = 500
GAUSSIAN_COPULA_EPOCHS = 30

# --- Часть 4: дифференциальная приватность ---
DP_DELTA = 1e-5
DP_EPSILONS = (1.0, 3.0, 10.0)
DP_NOISE_MULTIPLIER = 1.0
DP_MAX_GRAD_NORM = 1.0
DP_EPOCHS = int(os.environ.get("LAB8_DP_EPOCHS", "20"))

# --- Часть 5: гейты приёмки ---
GATES = {
    "direct_pii_matches": {"threshold": 0, "comparison": "<=", "описание": "прямые совпадения PII"},
    "rare_combinations": {"threshold": 0, "comparison": "<=", "описание": "комбинации count 1-2 на одного субъекта"},
    "singling_out_risk": {"threshold": None, "comparison": "<= baseline", "описание": "singling-out ≤ контроль"},
    "linkability_risk": {"threshold": None, "comparison": "<= baseline", "описание": "linkability ≤ контроль"},
    "inference_risk": {"threshold": None, "comparison": "<= baseline", "описание": "inference ≤ контроль"},
    "tstr_ratio": {"threshold": 0.90, "comparison": ">=", "описание": "TSTR ≥ 90% от baseline"},
    "group_completeness": {"threshold": 0.80, "comparison": ">=", "описание": "полнота ключевых групп"},
    "fairness_gap": {"threshold": 0.15, "comparison": "<=", "описание": "разрыв fairness в границах"},
}

# --- Часть 6 ---
DATASET_NAME = "logistics-delays-synthetic"
DATASET_VERSION = "1.0.0"
DATASET_LICENSE = "CC-BY-4.0"
FL_CLIENTS = 3
FL_ROUNDS = int(os.environ.get("LAB8_FL_ROUNDS", "5"))
