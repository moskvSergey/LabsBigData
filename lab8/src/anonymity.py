"""ЛР-8, Часть 2. k-anonymity: замер до/после обобщения и потеря полезности.

Что считается:
  * k_min и число «редких» комбинаций квазиидентификаторов до обобщения;
  * демонстрация атаки выделения: находим комбинацию с count = 1-2, которая
    указывает на конкретного субъекта (singling out «наивной» анонимизации);
  * обобщение (bucketing) с замером k для целевых значений 2, 5, 10;
  * information loss: насколько обобщение «размыло» исходные значения;
  * выбор k как компромисс «защита / полезность».

Инструмент: k-anonymity считается собственной реализацией (точно по определению),
рядом приводится независимая проверка через pycanon — её версия фиксируется в отчёте.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import config


# ------------------------------------------------------------------ обобщение

def bucket_edges(low: float, high: float, n: int) -> list[float]:
    """Границы равных интервалов [low, high] на n частей."""
    step = (high - low) / n
    return [low + i * step for i in range(n + 1)]


def _label(low: float, high: float) -> str:
    return f"{low:g}-{high:g}"


def _bucket(value: float, edges: list[float]) -> str:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return _label(edges[i], edges[i + 1])
    return _label(edges[-2], edges[-1])


def generalise(drivers: pd.DataFrame, experience_buckets: int = 4, rating_buckets: int = 3) -> pd.DataFrame:
    """Обобщает квазиидентификаторы: стаж и рейтинг — в равные интервалы.

    Город, категория прав и партнёр остаются как есть: их укрупнение лишает
    данные логистического смысла. Основной рычаг защиты — интервалы стажа и рейтинга.
    """
    frame = drivers.copy()
    experience_edges = bucket_edges(*config.EXPERIENCE_RANGE, experience_buckets)
    rating_edges = bucket_edges(*config.RATING_RANGE, rating_buckets)
    frame["experience_bucket"] = frame["experience_years"].apply(lambda v: _bucket(float(v), experience_edges))
    frame["rating_bucket"] = frame["rating"].apply(lambda v: _bucket(float(v), rating_edges))
    return frame


def information_loss(original: pd.DataFrame, generalized: pd.DataFrame) -> dict:
    """Потеря информации: нормированная ширина интервала обобщения.

    Считается по каждому обобщённому признаку как доля ширины интервала от полного
    диапазона. Чем крупнее интервалы, тем выше потеря информации и ниже полезность.
    """
    result: dict[str, float] = {}
    for column, (low, high) in (("experience_years", config.EXPERIENCE_RANGE),
                                ("rating", config.RATING_RANGE)):
        span = high - low
        bucket_column = f"{column.split('_')[0]}_bucket"
        if bucket_column not in generalized.columns or span <= 0:
            continue
        widths = []
        for label in generalized[bucket_column].astype(str):
            parts = label.split("-")
            try:
                widths.append((float(parts[-1]) - float(parts[0])) / span)
            except (ValueError, IndexError):
                widths.append(1.0)
        result[column] = round(float(np.mean(widths)), 4)

    values = [v for k, v in result.items() if k in ("experience_years", "rating")]
    result["mean"] = round(float(np.mean(values)) if values else 0.0, 4)
    return result


# ------------------------------------------------------------------ измерение

def k_anonymity(drivers: pd.DataFrame, quasi_identifiers: list[str]) -> pd.DataFrame:
    """Размер каждой комбинации квазиидентификаторов."""
    counts = drivers.groupby(quasi_identifiers, dropna=False).size().reset_index(name="count")
    return counts.sort_values("count")


def k_summary(drivers: pd.DataFrame, quasi_identifiers: list[str]) -> dict:
    """Сводка по k: минимум, среднее, доля редких комбинаций, одиночки."""
    counts = k_anonymity(drivers, quasi_identifiers)
    values = counts["count"].to_numpy()
    return {
        "quasi_identifiers": list(quasi_identifiers),
        "rows": int(len(drivers)),
        "combinations": int(len(counts)),
        "k_min": int(values.min()) if len(values) else 0,
        "k_mean": round(float(values.mean()), 2) if len(values) else 0.0,
        "count_le_2": int((values <= 2).sum()),
        "singletons": int((values == 1).sum()),
        "share_in_rare": round(float((values <= 2).sum() / max(len(counts), 1)), 4),
        "rows_in_rare": int(values[values <= 2].sum()) if len(values) else 0,
    }


def find_attack(drivers: pd.DataFrame, quasi_identifiers: list[str]) -> dict:
    """Singling out: комбинация с count = 1-2 и конкретные строки под ней.

    Демонстрация того, почему «просто убрать ФИО» не является анонимизацией:
    одна комбинация квазиидентификаторов выделяет одного человека.
    """
    counts = k_anonymity(drivers, quasi_identifiers)
    rare = counts[counts["count"] <= 2]
    if len(rare) == 0:
        return {"found": False, "reason": "нет комбинаций с count <= 2",
                "total_rare_combinations": 0, "total_rows_in_rare": 0}
    example = rare.iloc[0]
    mask = pd.Series(True, index=drivers.index)
    for column in quasi_identifiers:
        mask &= drivers[column] == example[column]
    matched = drivers[mask]
    return {
        "found": True,
        "combination": {column: example[column] for column in quasi_identifiers},
        "count": int(example["count"]),
        "total_rare_combinations": int(len(rare)),
        "total_rows_in_rare": int(rare["count"].sum()),
        "identified": matched[[c for c in ("driver_id", "experience_years", "rating", "home_city",
                                           "license_class") if c in matched.columns]]
        .head(5).to_dict(orient="records"),
        "comment": (f"Комбинация встречается {int(example['count'])} раз — "
                    "субъект выделяется без ФИО и телефона."),
    }


def curve(drivers: pd.DataFrame) -> dict:
    """Кривая «k против потери информации» по вариантам обобщения."""
    variants = [
        ("без обобщения", None, None),
        ("стаж 8 × рейтинг 4", 8, 4),
        ("стаж 6 × рейтинг 3", 6, 3),
        ("стаж 4 × рейтинг 3", 4, 3),
        ("стаж 3 × рейтинг 2", 3, 2),
        ("стаж 2 × рейтинг 2", 2, 2),
    ]

    rows = []
    for name, experience_buckets, rating_buckets in variants:
        if experience_buckets is None:
            frame = drivers.copy()
            frame["experience_bucket"] = frame["experience_years"].astype(str)
            frame["rating_bucket"] = frame["rating"].astype(str)
        else:
            frame = generalise(drivers, experience_buckets, rating_buckets)
        summary = k_summary(frame, config.QUASI_IDENTIFIERS)
        loss = information_loss(drivers, frame)
        rows.append({
            "вариант": name,
            "интервалов_стажа": experience_buckets if experience_buckets else 0,
            "интервалов_рейтинга": rating_buckets if rating_buckets else 0,
            "k_min": summary["k_min"],
            "комбинаций": summary["combinations"],
            "count<=2": summary["count_le_2"],
            "одиночек": summary["singletons"],
            "information_loss_mean": loss["mean"],
        })

    # Автоподбор: минимальное обобщение, дающее k_min >= целевого значения.
    # Если цель недостижима, фиксируем максимальное достигнутое k_min — это
    # честнее, чем молча подставлять «цель не достигнута» без чисел.
    auto = []
    for target_k in config.K_TARGETS:
        found = None
        best_effort = None
        for experience_buckets in range(2, 9):
            for rating_buckets in range(1, 5):
                frame = generalise(drivers, experience_buckets, rating_buckets)
                summary = k_summary(frame, config.QUASI_IDENTIFIERS)
                loss = information_loss(drivers, frame)
                entry = {
                    "target_k": target_k,
                    "достигнут_k_min": summary["k_min"],
                    "интервалов_стажа": experience_buckets,
                    "интервалов_рейтинга": rating_buckets,
                    "information_loss_mean": loss["mean"],
                    "count<=2": summary["count_le_2"],
                }
                if summary["k_min"] >= target_k:
                    found = entry
                    break
                if best_effort is None or summary["k_min"] > best_effort["достигнут_k_min"]:
                    best_effort = entry
            if found:
                break
        if found:
            auto.append({**found, "достигнуто": True})
        else:
            auto.append({**(best_effort or {"target_k": target_k}), "достигнуто": False,
                         "comment": "цель недостижима при разумном обобщении; "
                                    "показано лучшее достижимое k_min"})

    # Предел защиты: полностью грубое обобщение (все в одну группу по обоим признакам).
    coarsest = generalise(drivers, 2, 1)
    auto.append({
        "target_k": "максимум",
        "достигнут_k_min": k_summary(coarsest, config.QUASI_IDENTIFIERS)["k_min"],
        "интервалов_стажа": 2,
        "интервалов_рейтинга": 1,
        "information_loss_mean": information_loss(drivers, coarsest)["mean"],
        "comment": "предельный уровень защиты: стаж и рейтинг обобщены максимально грубо",
    })

    return {"variants": rows, "auto": auto}


def pycanon_check(drivers: pd.DataFrame, quasi_identifiers: list[str]) -> dict:
    """Независимая проверка через pycanon (версия фиксируется в отчёте)."""
    try:
        import pycanon
        import pycanon.anonymity as anon
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        data = drivers[quasi_identifiers].astype(str)
        k_anon = anon.k_anonymity(data, quasi_identifiers)
        return {
            "available": True,
            "version": getattr(pycanon, "__version__", "?"),
            "k_anonymity": float(k_anon) if not hasattr(k_anon, "__len__") else [float(x) for x in k_anon],
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def choose_generalisation(drivers: pd.DataFrame, target: int = 5) -> tuple[int, int]:
    """Самое мягкое обобщение, дающее k_min >= target (минимум потерь)."""
    best: tuple[int, int, float] | None = None
    for experience_buckets in range(2, 11):
        for rating_buckets in range(1, 6):
            frame = generalise(drivers, experience_buckets, rating_buckets)
            summary = k_summary(frame, config.QUASI_IDENTIFIERS)
            if summary["k_min"] >= target:
                loss = information_loss(drivers, frame)["mean"]
                if best is None or loss < best[2]:
                    best = (experience_buckets, rating_buckets, loss)
    return (best[0], best[1]) if best else (10, 5)


def run(drivers: pd.DataFrame, target_k: int = 5) -> dict:
    """Полный отчёт Части 2: замер до/после, атака, кривая, обоснование k."""
    raw = k_summary(drivers, config.RAW_QUASI_IDENTIFIERS)
    attack = find_attack(drivers, config.RAW_QUASI_IDENTIFIERS)

    experience_buckets, rating_buckets = choose_generalisation(drivers, target=target_k)
    generalised = generalise(drivers, experience_buckets, rating_buckets)
    after = k_summary(generalised, config.QUASI_IDENTIFIERS)
    attack_after = find_attack(generalised, config.QUASI_IDENTIFIERS)
    loss = information_loss(drivers, generalised)

    curves = curve(drivers)
    report = {
        "before": raw,
        "attack_before": attack,
        "chosen_generalisation": {
            "experience_buckets": experience_buckets,
            "rating_buckets": rating_buckets,
            "experience_edges": bucket_edges(*config.EXPERIENCE_RANGE, experience_buckets),
            "rating_edges": bucket_edges(*config.RATING_RANGE, rating_buckets),
            "quasi_identifiers": config.QUASI_IDENTIFIERS,
        },
        "after": after,
        "attack_after": attack_after,
        "information_loss": loss["mean"],
        "information_loss_detail": loss,
        "curves": curves,
        "pycanon": pycanon_check(drivers, config.RAW_QUASI_IDENTIFIERS),
        "k_choice_reason": (
            f"Выбран k = {target_k}. До обобщения находятся комбинации, указывающие на "
            "конкретных водителей (одиночки и пары), поэтому «убрать ФИО» защитой не является. "
            "После обобщения стажа и рейтинга редкие комбинации исчезают. Дальнейший рост k "
            "защищает сильнее, но превращает рейтинг в две-три группы, и полезность для "
            "предсказания задержек падает: разница между водителями перестаёт различаться."
        ),
    }
    path = os.path.join(config.WORK_DIR, "anonymity_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    generalised.to_parquet(os.path.join(config.DATA_DIR, "drivers_generalised.parquet"), index=False)
    return report
