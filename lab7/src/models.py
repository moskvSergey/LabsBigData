"""ЛР-7, Часть 4. Обучение и сравнение трёх конфигураций.

Конфигурации:
  * `tabular` — только табличные признаки сигнала;
  * `audio`   — только CLAP-эмбеддинг;
  * `both`    — конкатенация таблицы и эмбеддинга.

Все три обучаются на одном и том же сплите (одинаковые idx_train/idx_test),
иначе сравнение нечестное. Метрики: ROC-AUC, average precision и F1.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from . import config, join_modalities

CONFIGS = ("tabular", "audio", "both")
SEEDS = (config.SEED, config.SEED + 1, config.SEED + 2)


def _lgbm(seed: int, n_estimators: int = 300, learning_rate: float = 0.05):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=config.N_JOBS,
        verbosity=-1,
    )


def train_score(frame: pd.DataFrame, columns: list[str], idx_train, idx_test,
                seed: int = config.SEED, name: str = "model") -> dict:
    """Обучает probe-модель только на train и считает метрики на тесте."""
    y = frame[config.TARGET_COLUMN].to_numpy()
    model = _lgbm(seed)
    started = time.perf_counter()
    model.fit(frame.iloc[idx_train][columns], y[idx_train])
    fit_sec = time.perf_counter() - started

    proba = model.predict_proba(frame.iloc[idx_test][columns])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "name": name,
        "n_features": len(columns),
        "roc_auc": float(roc_auc_score(y[idx_test], proba)),
        "average_precision": float(average_precision_score(y[idx_test], proba)),
        "f1": float(f1_score(y[idx_test], pred)),
        "fit_sec": round(fit_sec, 3),
        "seed": seed,
    }
    print(f"{name:9s} ROC-AUC={metrics['roc_auc']:.4f}  AP={metrics['average_precision']:.4f}  "
          f"F1={metrics['f1']:.4f}  ({len(columns)} признаков, {fit_sec:.1f} с)")
    return metrics


def run_all_configs(frame: pd.DataFrame, idx_train, idx_test, seed: int = config.SEED) -> pd.DataFrame:
    """Считает все три конфигурации на одном сплите."""
    blocks = join_modalities.feature_blocks(frame)
    rows = [
        train_score(frame, blocks[name], idx_train, idx_test, seed=seed,
                    name={"tabular": "только таблица", "audio": "только аудио", "both": "обе модальности"}[name])
        for name in CONFIGS
    ]
    result = pd.DataFrame(rows)
    result["config"] = list(CONFIGS)
    return result


def multimodal_gain(result: pd.DataFrame) -> dict:
    """Прирост мультимодальности относительно лучшей одиночной моды."""
    by_config = dict(zip(result["config"], result["roc_auc"]))
    best_single = max(by_config["tabular"], by_config["audio"])
    return {
        "auc_tabular": round(by_config["tabular"], 4),
        "auc_audio": round(by_config["audio"], 4),
        "auc_both": round(by_config["both"], 4),
        "best_single": round(best_single, 4),
        "best_single_name": "таблица" if by_config["tabular"] >= by_config["audio"] else "аудио",
        "gain_abs": round(by_config["both"] - best_single, 4),
        "gain_rel_pct": round((by_config["both"] - best_single) / max(best_single, 1e-9) * 100, 2),
    }


def seed_stability(frame: pd.DataFrame, idx_train, idx_test, seeds=SEEDS) -> pd.DataFrame:
    """Повторяет прогон с другими seed: вывод не должен переворачиваться."""
    rows = []
    for seed in seeds:
        result = run_all_configs(frame, idx_train, idx_test, seed=seed)
        gain = multimodal_gain(result)
        rows.append({**gain, "seed": seed})
    return pd.DataFrame(rows)


def run_report(frame: pd.DataFrame, idx_train, idx_test) -> dict:
    """Полный отчёт Части 4: три конфигурации + стабильность + прирост."""
    main = run_all_configs(frame, idx_train, idx_test)
    stability = seed_stability(frame, idx_train, idx_test)
    report = {
        "configs": main.to_dict(orient="records"),
        "gain": multimodal_gain(main),
        "stability": stability.to_dict(orient="records"),
        "stability_gain_min": float(stability["gain_abs"].min()),
        "stability_gain_max": float(stability["gain_abs"].max()),
        "stability_conclusion_stable": bool(stability["gain_abs"].min() > -0.005),
        "split": join_modalities.describe_split(frame, idx_train, idx_test),
    }
    path = os.path.join(config.WORK_DIR, "configs_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report
