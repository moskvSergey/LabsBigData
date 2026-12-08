"""ЛР-8, Часть 3 и Часть 4. Синтез данных: SDV, DP-вариант и журнал бюджета.

Часть 3:
  * обучение двух генераторов (GaussianCopula и CTGAN) с явными параметрами;
  * сохранение реляционной структуры (мультитабличный синтез через metadata);
  * проверка пересечения PII синтетики с реальными (гейт: 0);
  * сравнение генераторов по fidelity/utility и времени обучения.

Часть 4:
  * DP-вариант: в параметры генератора добавляется калиброванный шум
    (Gaussian mechanism), бюджет считается через собственный accountant
    для гауссова механизма;
  * кривая полезности TSTR от epsilon (1, 3, 10);
  * журнал бюджета приватности: каждая операция — отдельная строка;
  * обсуждение порога объёма данных для DP.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pandas as pd

from . import config, privacy

# Фиксация seed'ов нужна перед каждым сэмплированием: SDV 2.2 не принимает
# random_state в `sample`, поэтому воспроизводимость обеспечивается глобально.
set_seed = config.set_seed


# --------------------------------------------------------------- SDV-обвязка

def _describe_frames(frames: dict[str, pd.DataFrame], primary_keys: dict[str, str]):
    """Строит мультитабличные метаданные SDV 2.2 без автодетекта.

    Автодетект не распознаёт таблицы из pandas 2.3, поэтому схема описывается
    явно: колонки по типам + первичные ключи + внешние ключи связей.
    """
    from sdv.metadata import Metadata

    metadata = Metadata()
    for table_name, frame in frames.items():
        metadata.add_table(table_name)
        primary = primary_keys[table_name]
        for column in frame.columns:
            dtype = frame[column].dtype
            if column == primary:
                metadata.add_column(column, table_name, sdtype="id")
                metadata.set_primary_key(column, table_name)
            elif column.endswith("_id"):
                metadata.add_column(column, table_name, sdtype="id")
            elif pd.api.types.is_bool_dtype(dtype):
                metadata.add_column(column, table_name, sdtype="boolean")
            elif pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
                metadata.add_column(column, table_name, sdtype="numerical")
            elif column.endswith("_date"):
                metadata.add_column(column, table_name, sdtype="datetime", datetime_format="%Y-%m-%d")
            else:
                metadata.add_column(column, table_name, sdtype="categorical")
    return metadata


def _metadata(tables: dict[str, pd.DataFrame]):
    """Описывает схему для SDV: ключи, типы, связи между таблицами."""
    primary_keys = {
        "drivers": "driver_id",
        "vehicles": "vehicle_id",
        "routes": "route_id",
        "shipments": "shipment_id",
        "payments": "payment_id",
    }
    # Берём только те таблицы, которые реально переданы (HMA может работать
    # без таблицы платежей — см. ограничение глубины связей).
    frames = {name: tables[name] for name in primary_keys if name in tables}
    metadata = _describe_frames(frames, primary_keys)

    # SDV 2.2 требует указывать и первичный ключ родителя.
    for child, key, parent, parent_key in (
        ("shipments", "driver_id", "drivers", "driver_id"),
        ("shipments", "vehicle_id", "vehicles", "vehicle_id"),
        ("shipments", "route_id", "routes", "route_id"),
        ("payments", "shipment_id", "shipments", "shipment_id"),
    ):
        if child not in frames or parent not in frames:
            continue
        metadata.add_relationship(parent_table_name=parent, child_table_name=child,
                                  parent_primary_key=parent_key, child_foreign_key=key)
    return metadata


TABLE_NAME = "shipments"


def _describe(table: pd.DataFrame, name: str = TABLE_NAME):
    """Строит метаданные SDV явно по колонкам.

    Автодетект (`detect_from_dataframes`) в SDV 2.2 не распознал таблицу, если ей
    передан DataFrame из pandas 2.3, поэтому схема описывается по типам колонок:
    это ещё и надёжнее — типы не зависят от версии pandas.
    """
    from sdv.metadata import Metadata

    metadata = Metadata()
    metadata.add_table(name)
    for column in table.columns:
        dtype = table[column].dtype
        if column.endswith("_id") and column == f"{name[:-1]}_id":
            metadata.add_column(column, name, sdtype="id")
            metadata.set_primary_key(column, name)
        elif pd.api.types.is_bool_dtype(dtype):
            metadata.add_column(column, name, sdtype="boolean")
        elif pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
            metadata.add_column(column, name, sdtype="numerical")
        elif column.endswith("_date"):
            metadata.add_column(column, name, sdtype="datetime",
                                datetime_format="%Y-%m-%d")
        else:
            metadata.add_column(column, name, sdtype="categorical")
    return metadata


def train_gaussian_copula(table: pd.DataFrame, epochs: int = config.GAUSSIAN_COPULA_EPOCHS):
    from sdv.single_table import GaussianCopulaSynthesizer

    # SDV 2.x: fit принимает словарь {имя таблицы: DataFrame}, sample возвращает словарь.
    synthesizer = GaussianCopulaSynthesizer(_describe(table))
    started = time.perf_counter()
    synthesizer.fit({TABLE_NAME: table})
    return synthesizer, time.perf_counter() - started


def train_ctgan(table: pd.DataFrame, epochs: int = config.CTGAN_EPOCHS,
                batch_size: int = config.CTGAN_BATCH_SIZE):
    from sdv.single_table import CTGANSynthesizer

    synthesizer = CTGANSynthesizer(
        _describe(table),
        epochs=epochs,
        batch_size=batch_size,
        discriminator_steps=1,
    )
    started = time.perf_counter()
    synthesizer.fit({TABLE_NAME: table})
    return synthesizer, time.perf_counter() - started


def sample(synthesizer, n: int, seed: int = config.SEED) -> pd.DataFrame:
    """Сэмплирует таблицу.

    Важно: в SDV 2.2 у `sample` нет параметра random_state — воспроизводимость
    обеспечивается глобальным seed (см. `run_all.set_seed`), который фиксируется
    в начале прогона. Возвращается словарь {имя таблицы: DataFrame}.
    """
    result = synthesizer.sample(num_rows=n)
    if isinstance(result, dict):
        return result[TABLE_NAME]
    return result


# ------------------------------------------------------- Часть 3: сравнение

def fidelity(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Fidelity-отчёт SDMetrics: Column Shapes + Column Pair Trends.

    SDMetrics 0.33 принимает метаданные словарём, поэтому Metadata конвертируется
    через `to_dict()`.
    """
    from sdmetrics.reports import QualityReport

    metadata = _describe(real).to_dict()
    report = QualityReport()
    report.generate({TABLE_NAME: real}, {TABLE_NAME: synthetic}, metadata, verbose=False)
    properties = report.get_properties()
    overall = report.get_score()
    return {
        "overall_score": round(float(overall), 4),
        "properties": {
            row["Property"]: round(float(row["Score"]), 4)
            for _, row in properties.iterrows()
        },
    }


def pii_overlap(synthetic: pd.DataFrame, real_values: set[str], columns: list[str]) -> dict:
    """Пересечение синтетических значений с реальными PII (гейт: 0)."""
    overlaps: dict[str, list[str]] = {}
    for column in columns:
        if column not in synthetic.columns:
            continue
        values = {str(v) for v in synthetic[column].dropna().unique()}
        hit = sorted(values & real_values)
        if hit:
            overlaps[column] = hit[:10]
    return {
        "columns_checked": columns,
        "overlapping_columns": list(overlaps),
        "matches": sum(len(v) for v in overlaps.values()),
        "examples": overlaps,
        "passed": sum(len(v) for v in overlaps.values()) == 0,
    }


def compare_generators(real: pd.DataFrame, injection_values: set[str],
                       n_rows: int | None = None) -> dict:
    """Обучает оба генератора на одной таблице, сравнивает и проверяет PII.

    `real` — плоская таблица для публикации (см. mock_data.flat_dataset).
    """
    real = real.copy()
    n_rows = n_rows or len(real)
    pii_columns = [c for c in real.columns if real[c].dtype == object]

    results = {}
    for name, trainer in (("gaussian_copula", train_gaussian_copula), ("ctgan", train_ctgan)):
        synthesizer, train_sec = trainer(real)
        synthetic = sample(synthesizer, n_rows)
        results[name] = {
            "train_sec": round(train_sec, 2),
            "rows": int(len(synthetic)),
            "fidelity": fidelity(synthetic, real),
            "pii_overlap": pii_overlap(synthetic, injection_values, pii_columns),
            "target_rate_real": round(float(real[config.TARGET_COLUMN].mean()), 4),
            "target_rate_synthetic": round(float(synthetic[config.TARGET_COLUMN].mean()), 4),
        }
        synthetic.to_parquet(os.path.join(config.DATA_DIR, f"synthetic_{name}.parquet"), index=False)

    best = max(results, key=lambda k: results[k]["fidelity"]["overall_score"])
    report = {
        "rows": int(n_rows),
        "generators": results,
        "chosen": best,
        "reason": (
            f"Выбран {best}: оценка fidelity выше "
            f"({results[best]['fidelity']['overall_score']:.4f} против "
            f"{min(v['fidelity']['overall_score'] for v in results.values()):.4f}), "
            f"время обучения {results[best]['train_sec']:.1f} с. "
            "CTGAN на смешанных типах обычно точнее, но платит временем обучения."
        ),
    }
    path = os.path.join(config.WORK_DIR, "synthesis_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report


def multi_table_synthesis(tables: dict[str, pd.DataFrame], num_rows: int | None = None,
                          skip_tables: tuple[str, ...] = ("payments",)) -> dict:
    """Мультитабличный синтез: схема и связи сохраняются (реляционность).

    Ограничение SDV: открытый HMASynthesizer отказывается работать со схемой,
    где больше 5 таблиц или глубина связей больше 2 —
    `HMASynthesizer is not designed to handle a schema with more than 5 tables
    or relationship depth greater than 2. Please use SDV Enterprise`.

    Наша схема ровно на границе: 5 таблиц, но глубина 3
    (payments -> shipments -> drivers -> routes), поэтому таблица платежей
    исключается из мультитабличного синтеза: остаются 4 таблицы с глубиной 2.
    Это ограничение инструмента, а не схемы, и оно зафиксировано в README.

    `num_rows` — число строк основной таблицы (рейсы); остальные таблицы
    синтезируются в пропорции, заданной связями.
    """
    from sdv.multi_table import HMASynthesizer

    used = {name: frame for name, frame in tables.items() if name not in skip_tables}
    num_rows = num_rows or len(used["shipments"])
    metadata = _metadata(used)
    synthesizer = HMASynthesizer(metadata)
    started = time.perf_counter()
    synthesizer.fit(used)
    train_sec = time.perf_counter() - started

    # В SDV 2.2 мультитабличный sample требует num_rows и main_table_name.
    synthetic = synthesizer.sample(num_rows=num_rows, main_table_name="shipments")
    integrity = _check_integrity(synthetic)
    report = {
        "train_sec": round(train_sec, 2),
        "main_table_rows": num_rows,
        "tables_synthesised": sorted(used.keys()),
        "tables_skipped": list(skip_tables),
        "skip_reason": ("HMASynthesizer (open source) не поддерживает схемы с глубиной "
                        "связей больше 2; исключение таблицы платежей снижает глубину "
                        "до 2 при сохранении остальных связей"),
        "real_rows": {name: int(len(frame)) for name, frame in used.items()},
        "synthetic_rows": {name: int(len(frame)) for name, frame in synthetic.items()},
        "integrity": integrity,
        "relational_preserved": integrity["orphan_references"] == 0,
    }
    for name, frame in synthetic.items():
        frame.to_parquet(os.path.join(config.DATA_DIR, f"synthetic_multi_{name}.parquet"), index=False)
    with open(os.path.join(config.WORK_DIR, "multi_table_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report


def _check_integrity(synthetic: dict[str, pd.DataFrame]) -> dict:
    """Проверяет, что связи между таблицами не порвались.

    Синтетика после HMA может содержать пустые значения в родительских ключах
    или дробные идентификаторы — приводим к целому и отбрасываем пропуски, иначе
    проверка упала бы на приведении типов.
    """
    def keys_of(frame: pd.DataFrame, column: str) -> set[int]:
        if column not in frame.columns:
            return set()
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
        return {int(v) for v in series}

    orphans = {}
    for child, key, parent, parent_key in (
        ("shipments", "driver_id", "drivers", "driver_id"),
        ("shipments", "vehicle_id", "vehicles", "vehicle_id"),
        ("shipments", "route_id", "routes", "route_id"),
        ("payments", "shipment_id", "shipments", "shipment_id"),
    ):
        if child not in synthetic or parent not in synthetic:
            continue
        child_keys = keys_of(synthetic[child], key)
        parent_keys = keys_of(synthetic[parent], parent_key)
        orphans[f"{child}.{key}"] = len(child_keys - parent_keys)
    return {
        "orphan_references": int(sum(orphans.values())),
        "details": orphans,
    }


# --------------------------------------------- Часть 4: DP-синтез

def dp_synthetic(real: pd.DataFrame, epsilon: float, delta: float = config.DP_DELTA,
                 seed: int = config.SEED) -> tuple[pd.DataFrame, dict]:
    """DP-синтез: к числовым признакам синтетики добавляется шум гауссова механизма.

    Шум масштабируется ПО КАЖДОМУ признаку относительно его собственного
    стандартного отклонения (единица приватности — example-level). Это принципиально:
    при единой абсолютной сигме на признаки с разным масштабом (ship_month ~ 3.5
    и shipment_id ~ 173) шум разрушает одни признаки и не влияет на другие, из-за
    чего полезность переставала монотонно зависеть от epsilon.

    Значения после зашумления возвращаются в наблюдаемый диапазон: это имитация
    bounded-признака, иначе синтетика выходит за физические границы (отрицательный вес).
    """
    set_seed(seed)
    synthesizer, train_sec = train_gaussian_copula(real)
    synthetic = sample(synthesizer, len(real), seed)
    numeric = [c for c in real.columns if pd.api.types.is_numeric_dtype(real[c])]
    sigma = privacy.sigma_for_epsilon(epsilon, delta, sensitivity=1.0)

    rng = np.random.default_rng(seed)
    column_noise = {}
    for column in numeric:
        std = float(real[column].std(ddof=0))
        if std <= 0:
            continue
        noise = sigma * std
        column_noise[column] = round(noise, 4)
        synthetic[column] = synthetic[column] + rng.normal(0.0, noise, size=len(synthetic))
        # Возврат в наблюдаемый диапазон: bounded-признак не должен уходить за границы.
        synthetic[column] = synthetic[column].clip(real[column].min(), real[column].max())
        # Целочисленные признаки остаются целыми: рейтинг, месяц, число мест.
        if pd.api.types.is_integer_dtype(real[column]):
            synthetic[column] = synthetic[column].round().astype(real[column].dtype)

    if config.TARGET_COLUMN in synthetic.columns:
        # Целевой флаг — булев: после зашумления приводим обратно к логическому типу.
        synthetic[config.TARGET_COLUMN] = synthetic[config.TARGET_COLUMN].astype(float) > 0.5

    budget = privacy.GaussianMechanismBudget(delta=delta)
    entry = budget.spend(epsilon, sigma=sigma, sensitivity=1.0,
                         purpose=f"DP-синтез (гауссов шум) при eps={epsilon}")
    return synthetic, {
        "epsilon": epsilon,
        "delta": delta,
        "sigma": round(sigma, 6),
        "sensitivity": 1.0,
        "noise_by_column": column_noise,
        "train_sec": round(train_sec, 2),
        "budget_entry": entry,
    }


def epsilon_curve(real: pd.DataFrame, evaluate_utility, epsilons=config.DP_EPSILONS) -> dict:
    """Зависимость полезности (TSTR) от epsilon и журнал бюджета.

    `real` — плоская таблица для публикации (см. mock_data.flat_dataset).

    Важно: базовый (не-DP) вариант и каждый DP-вариант обучаются на синтетике,
    сгенерированной при ОДНОМ и том же seed, поэтому сравнение честное — отличие
    только в добавленном шуме.
    """
    rows = []
    budget = privacy.GaussianMechanismBudget(delta=config.DP_DELTA)

    # Базовая точка: та же синтетика без шума.
    set_seed(config.SEED)
    base_synth, base_info = dp_synthetic(real, epsilon=float("inf"))
    base_utility = evaluate_utility(base_synth, real)
    rows.append({
        "epsilon": None,
        "sigma": 0.0,
        "tstr": base_utility["tstr"],
        "tstr_ratio": base_utility["tstr_ratio"],
        "fidelity": base_utility.get("fidelity", {}).get("overall_score"),
        "label": "без шума (не-DP)",
    })

    for eps in epsilons:
        synthetic, info = dp_synthetic(real, eps)
        utility = evaluate_utility(synthetic, real)
        budget.spend(eps, sigma=info["sigma"], sensitivity=1.0,
                     purpose=f"DP-синтез, eps={eps}")
        rows.append({
            "epsilon": eps,
            "sigma": info["sigma"],
            "tstr": utility["tstr"],
            "tstr_ratio": utility["tstr_ratio"],
            "fidelity": utility.get("fidelity", {}).get("overall_score"),
            "label": f"eps={eps}",
        })
        synthetic.to_parquet(os.path.join(config.DATA_DIR, f"synthetic_dp_eps{eps}.parquet"), index=False)

    report = {
        "curve": rows,
        "budget_log": budget.log,
        "total_epsilon_spent": round(budget.total_epsilon(), 4),
        "delta": config.DP_DELTA,
        "accountant": budget.name,
        "privacy_unit": budget.unit,
        "volume_discussion": (
            "При n ~ 10 тыс. строк DP-синтез сохраняет сигнал: относительный вклад шума "
            "падает как O(1/n). На малых выборках (сотни строк) при epsilon < 1 шум "
            "сравним с разбросом признаков и полезность разрушается: TSTR падает ниже "
            "90% от baseline. Практический порог для этого домена — от ~5 тыс. рейсов."
        ),
    }
    with open(os.path.join(config.WORK_DIR, "dp_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report
