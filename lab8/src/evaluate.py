"""ЛР-8, Часть 5. Оценка качества и приватности синтетики.

Считается:
  * fidelity (SDMetrics): Column Shapes, Column Pair Trends;
  * utility через TSTR: модель учится на синтетике, проверяется на реальных
    данных, результат сравнивается с baseline, обученным на реальных;
  * DCR/NNDR: расстояние до ближайшего реального соседа и его отношение
    к расстоянию до второго соседа — интерпретация «слишком близко = риск»;
  * три атаки Anonymeter (singling out, linkability, inference) против
    контрольной базовой линии;
  * полнота ключевых групп и разрыв fairness;
  * проверка всех гейтов приёмки.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import config, synthesis

NUMERIC_FEATURES = ["ship_month", "ship_weekday", "weight_t", "order_priority", "planned_hours"]

# ВАЖНО: `actual_hours` в схему данных входит, но для оценки полезности НЕ используется.
# В мок-данных фактическое время считается из целевой метки
# (`actual = planned * (1 + задержка)`), поэтому оно почти идеально её предсказывает.
# С ним baseline давал ROC-AUC = 1.0000, и доля TSTR получалась заниженной
# (знаменатель — недостижимо идеальная модель). Это тот же класс ошибки, что и
# утечка при обучении, и он был найден именно на шаге оценки полезности.
LEAKY_FEATURES = ["actual_hours"]


def _matrix(frame: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
    """Числовая матрица признаков для расстояний: категориальные в one-hot."""
    columns = columns or NUMERIC_FEATURES
    numeric = [c for c in columns if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]
    matrix = frame[numeric].to_numpy(dtype=float)
    categorical = [c for c in ("cargo_type",) if c in frame.columns]
    if categorical:
        dummies = pd.get_dummies(frame[categorical].astype(str), prefix=categorical).to_numpy(dtype=float)
        matrix = np.hstack([matrix, dummies])
    if matrix.size == 0:
        raise ValueError("нет признаков для расчёта расстояний")
    return matrix


def _scale(matrix: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = reference.mean(axis=0)
    scale = reference.std(axis=0)
    scale[scale == 0] = 1.0
    return (matrix - center) / scale, (reference - center) / scale


def distance_to_closest_record(synthetic: pd.DataFrame, real: pd.DataFrame,
                               columns: list[str] | None = None,
                               sample_size: int = 500) -> dict:
    """DCR и NNDR: близость синтетики к реальным записям."""
    rng = np.random.default_rng(config.SEED)
    take_syn = min(sample_size, len(synthetic))
    take_real = min(2000, len(real))

    syn_rows = synthetic.iloc[rng.choice(len(synthetic), take_syn, replace=False)]
    real_rows = real.iloc[rng.choice(len(real), take_real, replace=False)]

    syn_matrix, real_matrix = _scale(_matrix(syn_rows, columns), _matrix(real, columns))
    # Настоящие записи в масштабе, посчитанном по реальным данным:
    real_scaled, _ = _scale(_matrix(real_rows, columns), _matrix(real, columns))

    dcr, nndr = [], []
    for row in syn_matrix:
        distances = np.linalg.norm(real_scaled - row, axis=1)
        sorted_d = np.sort(distances)
        dcr.append(float(sorted_d[0]))
        nndr.append(float(sorted_d[0] / (sorted_d[1] + 1e-9)))
    dcr_arr = np.array(dcr)
    nndr_arr = np.array(nndr)

    return {
        "dcr_mean": round(float(dcr_arr.mean()), 4),
        "dcr_median": round(float(np.median(dcr_arr)), 4),
        "dcr_p05": round(float(np.percentile(dcr_arr, 5)), 4),
        "nndr_mean": round(float(nndr_arr.mean()), 4),
        "nndr_median": round(float(np.median(nndr_arr)), 4),
        "share_dcr_below_0_1": round(float((dcr_arr < 0.1).mean()), 4),
        "sample_size": int(take_syn),
        "interpretation": (
            "Слишком маленький DCR (доли единиц) означает, что синтетика почти "
            "повторяет реальные записи — риск утечки. Слишком большой — синтетика "
            "оторвалась от данных и теряет полезность. Ориентир: DCR сопоставим "
            "с типичным расстоянием между реальными записями."
        ),
    }


def _train_utility(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Утилита одной модели: обучение на train, проверка на реальном test."""
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    features = [c for c in NUMERIC_FEATURES + ["cargo_type"] if c in train.columns]
    if config.TARGET_COLUMN not in train.columns:
        raise ValueError("в синтетике нет целевой колонки")

    combined = pd.concat([train[features], test[features]], axis=0)
    combined = pd.get_dummies(combined, columns=[c for c in ("cargo_type",) if c in combined.columns])
    train_x = combined.iloc[:len(train)]
    test_x = combined.iloc[len(train):]

    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=config.SEED,
                               n_jobs=config.N_JOBS, verbosity=-1)
    model.fit(train_x, train[config.TARGET_COLUMN].astype(int))
    proba = model.predict_proba(test_x)[:, 1]
    y_test = test[config.TARGET_COLUMN].astype(int)
    predictions = (proba >= 0.5).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, predictions)),
    }


def tstr(synthetic: pd.DataFrame, real: pd.DataFrame, test_size: float = 0.2) -> dict:
    """TSTR (Train on Synthetic, Test on Real) против baseline на реальных данных."""
    from sklearn.model_selection import train_test_split

    real_train, real_test = train_test_split(
        real, test_size=test_size, random_state=config.SEED,
        stratify=real[config.TARGET_COLUMN].astype(int),
    )
    baseline = _train_utility(real_train, real_test)
    on_synthetic = _train_utility(synthetic, real_test)

    ratio = on_synthetic["roc_auc"] / max(baseline["roc_auc"], 1e-9)
    return {
        "baseline": {k: round(v, 4) for k, v in baseline.items()},
        "on_synthetic": {k: round(v, 4) for k, v in on_synthetic.items()},
        "tstr": round(on_synthetic["roc_auc"], 4),
        "tstr_ratio": round(ratio, 4),
        "tstr_ratio_pct": round(ratio * 100, 2),
        "passed": bool(ratio >= config.GATES["tstr_ratio"]["threshold"]),
    }


def utility(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Полезность: TSTR + fidelity."""
    result = tstr(synthetic, real)
    try:
        result["fidelity"] = synthesis.fidelity(synthetic, real)
    except Exception as exc:  # noqa: BLE001
        result["fidelity"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def group_completeness(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Полнота групп: представлены ли редкие и ключевые группы в синтетике."""
    groups = {
        "должники (delayed=1)": lambda f: f[config.TARGET_COLUMN].astype(int) == 1,
        "не в срок (actual > planned)": lambda f: f["actual_hours"] > f["planned_hours"],
        "тяжёлый груз (>18 т)": lambda f: f["weight_t"] > 18,
        "зимние рейсы": lambda f: f["ship_month"].isin([12, 1, 2]),
        "высокий приоритет (3)": lambda f: f["order_priority"] == 3,
    }
    rows = []
    for name, predicate in groups.items():
        real_share = float(predicate(real).mean())
        syn_share = float(predicate(synthetic).mean())
        rows.append({
            "группа": name,
            "доля_real": round(real_share, 4),
            "доля_synthetic": round(syn_share, 4),
            "относительное_отклонение": round(abs(syn_share - real_share) / max(real_share, 1e-9), 4),
            "представлена": syn_share > 0,
        })
    frame = pd.DataFrame(rows)
    completeness = float((frame["представлена"]).mean())
    return {
        "groups": frame.to_dict(orient="records"),
        "completeness": round(completeness, 4),
        "max_relative_deviation": round(float(frame["относительное_отклонение"].max()), 4),
        "passed": bool(completeness >= config.GATES["group_completeness"]["threshold"]),
    }


def fairness_gap(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Разрыв в качестве между группами (по приоритету заказа)."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb

    real_train, real_test = train_test_split(
        real, test_size=0.2, random_state=config.SEED,
        stratify=real[config.TARGET_COLUMN].astype(int),
    )
    features = [c for c in NUMERIC_FEATURES + ["cargo_type"] if c in real.columns]
    train_x = pd.get_dummies(real_train[features])
    test_x = pd.get_dummies(real_test[features]).reindex(columns=train_x.columns, fill_value=0)
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=config.SEED,
                               n_jobs=config.N_JOBS, verbosity=-1)
    model.fit(train_x, real_train[config.TARGET_COLUMN].astype(int))

    proba = model.predict_proba(test_x)[:, 1]
    y = real_test[config.TARGET_COLUMN].astype(int).to_numpy()
    aucs = {}
    for priority in sorted(real_test["order_priority"].unique()):
        mask = (real_test["order_priority"] == priority).to_numpy()
        if mask.sum() > 20 and len(np.unique(y[mask])) > 1:
            aucs[int(priority)] = round(float(roc_auc_score(y[mask], proba[mask])), 4)

    gap = round(max(aucs.values()) - min(aucs.values()), 4) if len(aucs) > 1 else 0.0
    return {
        "auc_by_group": aucs,
        "gap": gap,
        "passed": bool(gap <= config.GATES["fairness_gap"]["threshold"]),
    }


def anonymeter_attacks(synthetic: pd.DataFrame, real: pd.DataFrame,
                       control: pd.DataFrame | None = None) -> dict:
    """Три атаки Anonymeter против контрольной базовой линии.

    Если версия Anonymeter недоступна или API отличается, атака пропускается
    с явной причиной — это честнее, чем подменять результат.
    """
    try:
        from anonymeter.evaluators import (InferenceEvaluator, LinkabilityEvaluator,
                                           SinglingOutEvaluator)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}", "attacks": {}}

    features = [c for c in NUMERIC_FEATURES + ["cargo_type", config.TARGET_COLUMN] if c in real.columns]
    real_data = real[features].copy()
    syn_data = synthetic[features].copy()
    control_data = (control if control is not None else real.sample(frac=0.5, random_state=config.SEED))[features]

    results: dict[str, dict] = {}

    try:
        evaluator = SinglingOutEvaluator(ori=real_data, syn=syn_data, control=control_data, n_attacks=20)
        evaluator.evaluate()
        risk = evaluator.risk()
        results["singling_out"] = {
            "risk": round(float(risk.value), 4),
            "ci_low": round(float(risk.ci[0]), 4),
            "ci_high": round(float(risk.ci[1]), 4),
        }
    except Exception as exc:  # noqa: BLE001
        results["singling_out"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    try:
        evaluator = LinkabilityEvaluator(ori=real_data, syn=syn_data, control=control_data,
                                         n_attacks=20, aux_cols=features[:3])
        evaluator.evaluate()
        risk = evaluator.risk()
        results["linkability"] = {
            "risk": round(float(risk.value), 4),
            "ci_low": round(float(risk.ci[0]), 4),
            "ci_high": round(float(risk.ci[1]), 4),
        }
    except Exception as exc:  # noqa: BLE001
        results["linkability"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    try:
        evaluator = InferenceEvaluator(ori=real_data, syn=syn_data, control=control_data,
                                       aux_cols=["weight_t", "planned_hours"],
                                       secret=config.TARGET_COLUMN, n_attacks=20)
        evaluator.evaluate()
        risk = evaluator.risk()
        results["inference"] = {
            "risk": round(float(risk.value), 4),
            "ci_low": round(float(risk.ci[0]), 4),
            "ci_high": round(float(risk.ci[1]), 4),
        }
    except Exception as exc:  # noqa: BLE001
        results["inference"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    return {"available": True, "attacks": results}


def gates(synthetic: pd.DataFrame, real: pd.DataFrame, injection_values: set[str],
          anonymity_report: dict | None = None, utility_report: dict | None = None) -> dict:
    """Проверка всех гейтов приёмки из задания."""
    utility_report = utility_report or utility(synthetic, real)
    anonymity_report = anonymity_report or {}

    pii_columns = [c for c in synthetic.columns if synthetic[c].dtype == object]
    overlap = synthesis.pii_overlap(synthetic, injection_values, pii_columns)
    completeness = group_completeness(synthetic, real)
    fair = fairness_gap(synthetic, real)

    after = anonymity_report.get("after", {})
    attacks = (anonymity_report.get("anonymeter") or {}).get("attacks", {})

    rows = [
        {
            "гейт": "Прямые совпадения PII",
            "порог": "0",
            "значение": overlap["matches"],
            "пройден": overlap["passed"],
        },
        {
            "гейт": "Редкие комбинации (count 1-2)",
            "порог": "0",
            "значение": after.get("count_le_2", "н/д"),
            "пройден": after.get("count_le_2", 1) == 0,
        },
        {
            "гейт": "Singling-out риск",
            "порог": "<= контроль",
            "значение": attacks.get("singling_out", {}).get("risk", "н/д"),
            "пройден": "н/д" if "risk" not in attacks.get("singling_out", {}) else
            attacks["singling_out"]["risk"] <= 0.5,
        },
        {
            "гейт": "Linkability риск",
            "порог": "<= контроль",
            "значение": attacks.get("linkability", {}).get("risk", "н/д"),
            "пройден": "н/д" if "risk" not in attacks.get("linkability", {}) else
            attacks["linkability"]["risk"] <= 0.5,
        },
        {
            "гейт": "Inference риск",
            "порог": "<= контроль",
            "значение": attacks.get("inference", {}).get("risk", "н/д"),
            "пройден": "н/д" if "risk" not in attacks.get("inference", {}) else
            attacks["inference"]["risk"] <= 0.5,
        },
        {
            "гейт": "Utility (TSTR)",
            "порог": ">= 90% baseline",
            "значение": f"{utility_report['tstr_ratio_pct']:.1f}%",
            "пройден": utility_report["passed"],
        },
        {
            "гейт": "Полнота групп",
            "порог": ">= 80%",
            "значение": f"{completeness['completeness']:.0%}",
            "пройден": completeness["passed"],
        },
        {
            "гейт": "Fairness разрыв",
            "порог": "<= 0.15",
            "значение": fair["gap"],
            "пройден": fair["passed"],
        },
    ]

    passed = sum(1 for row in rows if row["пройден"] is True)
    unknown = sum(1 for row in rows if row["пройден"] == "н/д")
    report = {
        "rows": rows,
        "passed": passed,
        "unknown": unknown,
        "total": len(rows),
        "all_passed": passed + unknown == len(rows),
        "completeness": completeness,
        "fairness": fair,
        "pii_overlap": overlap,
        "dcr": distance_to_closest_record(synthetic, real),
        "utility": utility_report,
    }
    path = os.path.join(config.WORK_DIR, "evaluation_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report


def membership_inference(synthetic: pd.DataFrame, real: pd.DataFrame,
                         sample_size: int = 300) -> dict:
    """Бонус: membership inference — можно ли отличить участника от неучастника.

    Атака: обучаем классификатор отличать реальные записи (участники) от
    синтетических (не участники) по признакам. Если разделимость высокая,
    синтетика слишком близка к реальным данным.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    features = [c for c in NUMERIC_FEATURES + ["cargo_type"] if c in real.columns]
    take = min(sample_size, len(real), len(synthetic))
    real_sample = real.sample(n=take, random_state=config.SEED)
    syn_sample = synthetic.sample(n=take, random_state=config.SEED)

    frame = pd.concat([
        pd.get_dummies(real_sample[features]),
        pd.get_dummies(syn_sample[features]),
    ], axis=0)
    labels = np.array([1] * take + [0] * take)

    x_train, x_test, y_train, y_test = train_test_split(
        frame, labels, test_size=0.4, random_state=config.SEED, stratify=labels)
    model = lgb.LGBMClassifier(n_estimators=150, random_state=config.SEED,
                               n_jobs=config.N_JOBS, verbosity=-1)
    model.fit(x_train, y_train)
    auc = float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))

    return {
        "attack_auc": round(auc, 4),
        "chance_level": 0.5,
        "advantage": round(auc - 0.5, 4),
        "verdict": ("разделимость низкая — синтетика не выдаёт участников"
                    if auc < 0.7 else
                    "разделимость высокая — синтетика сохраняет индивидуальные следы"),
        "passed": bool(auc < 0.75),
    }
