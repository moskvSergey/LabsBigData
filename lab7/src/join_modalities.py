"""ЛР-7, Часть 3. Join эмбеддингов с табличными признаками без утечки.

Ключ соединения — `item_id` (сквозной индекс клипа в срезе). Join выполняется
через inner merge с обязательной проверкой, что число строк не изменилось:
тихая потеря строк — самая частая ошибка в мультимодальных пайплайнах.

Разделение на train/test делается ДО любых операций, зависящих от данных,
и группируется по `clip_id`: один исходный клип UrbanSound8K нарезан на
несколько четырёхсекундных фрагментов, и если фрагменты одного клипа попадут
и в train, и в test, оценка будет завышена. Это и есть главный риск утечки
в этом датасете.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import config


def join_modalities(table: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """Склеивает табличные признаки и эмбеддинги по ключу item_id."""
    if len(table) != len(vectors):
        raise ValueError(f"число векторов ({len(vectors)}) не совпадает с числом строк ({len(table)})")

    emb = pd.DataFrame(vectors, columns=config.AUDIO_COLUMNS)
    emb.insert(0, "item_id", table["item_id"].to_numpy())

    before = len(table)
    merged = table.merge(emb, on="item_id", how="inner")
    after = len(merged)

    # Проверка из задания: join не должен молча терять строки.
    assert after == before, f"join потерял строки: было {before}, стало {after}"
    assert not merged[config.AUDIO_COLUMNS].isna().any().any(), "в эмбеддингах появились пропуски"

    return merged


def feature_blocks(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Имена колонок трёх конфигураций из Части 4."""
    return {
        "tabular": list(config.TABULAR_COLUMNS),
        "audio": list(config.AUDIO_COLUMNS),
        "both": list(config.TABULAR_COLUMNS) + list(config.AUDIO_COLUMNS),
    }


def grouped_split(frame: pd.DataFrame, test_size: float = 0.2, seed: int = config.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Разделение train/test с группировкой по clip_id.

    Группировка критична: фрагменты одного клипа не должны разъезжаться по
    train и test. Используем sklearn.StratifiedGroupKFold: он одновременно
    сохраняет доли классов и не разрывает группы — это надёжнее ручного отбора.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = max(2, int(round(1.0 / test_size)))          # 0.2 -> 5 фолдов
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = frame[config.TARGET_COLUMN].to_numpy()
    groups = frame["clip_id"].to_numpy()
    idx_train, idx_test = next(splitter.split(np.zeros(len(frame)), y, groups))

    overlap = set(groups[idx_train]) & set(groups[idx_test])
    assert not overlap, f"клипы попали и в train, и в test: {list(overlap)[:5]}"
    assert len(idx_train) + len(idx_test) == len(frame), "разделение потеряло строки"
    return idx_train, idx_test


def describe_split(frame: pd.DataFrame, idx_train: np.ndarray, idx_test: np.ndarray) -> dict:
    train, test = frame.iloc[idx_train], frame.iloc[idx_test]
    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_clips": int(train["clip_id"].nunique()),
        "test_clips": int(test["clip_id"].nunique()),
        "clip_overlap": int(len(set(train["clip_id"]) & set(test["clip_id"]))),
        "train_target_rate": round(float(train[config.TARGET_COLUMN].mean()), 4),
        "test_target_rate": round(float(test[config.TARGET_COLUMN].mean()), 4),
        "train_classes": int(train["class_id"].nunique()),
        "test_classes": int(test["class_id"].nunique()),
    }


def leakage_notes() -> list[str]:
    """Где могла бы возникнуть утечка и как она исключена (требование отчёта)."""
    return [
        "Разделение train/test выполняется до обучения probe-моделей и до отбора признаков; "
        "тестовая часть не участвует ни в каких преобразованиях.",
        "Группировка по clip_id: фрагменты одного исходного клипа не разъезжаются по train/test "
        "(иначе модель запоминает сам клип, а не класс).",
        "CLAP-энкодер заморожен: веса не обучаются на нашем срезе, поэтому утечки через "
        "предобучение нет.",
        "StandardScaler (если используется) фитится только на train и применяется к тесту.",
        "Целевая метка не входит в список признаков ни в одной из трёх конфигураций.",
        "Аудио-признаки (RMS, спектр) считаются по самому клипу и не используют меток.",
    ]


def save_report(report: dict, name: str = "join_report.json") -> str:
    path = os.path.join(config.WORK_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return path
