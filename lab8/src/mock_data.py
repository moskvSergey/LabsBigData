"""ЛР-8, Часть 1. Генерация мок-данных BI-схемы «логистика» (вариант 8).

Вариант 8 по таблице задания — домен «логистика»: рейсы / груз / опоздания,
целевая задача — предсказать задержку рейса.

ВАЖНО: реальные персональные данные не используются. Все значения (включая PII)
генерируются Faker("ru_RU") с фиксированным seed — это синтетическая подстановка
по схеме, а не выгрузка из реальной системы. Схема повторяет структуру BI:
таблица фактов (рейсы) + справочники (водители, транспортные средства, маршруты).

Утечка PII в синтетику — отдельный риск ЛР-8: если генератор обучен на данных
с реальными ФИО/телефонами, он может воспроизвести их дословно. Поэтому здесь PII
внедряется контролируемо, чтобы можно было замерить precision/recall детекторов
и проверить пересечение синтетики с исходными PII (гейт: 0 совпадений).
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config

# Справочники домена
CITIES = [
    ("Томск", "Асино", 120, 2.5),
    ("Томск", "Новосибирск", 260, 4.0),
    ("Новосибирск", "Омск", 650, 9.0),
    ("Кемерово", "Томск", 190, 3.5),
    ("Красноярск", "Кемерово", 520, 7.5),
    ("Барнаул", "Новосибирск", 230, 3.5),
    ("Томск", "Кемерово", 190, 3.5),
    ("Омск", "Тюмень", 550, 8.0),
]
CARGO_TYPES = ["бытовая техника", "продукты", "стройматериалы", "мебель",
               "медикаменты", "автозапчасти", "одежда", "электроника"]
VEHICLE_KINDS = ["фура", "рефрижератор", "тент", "изотерм", "бортовой"]
LICENSE_CLASSES = ["B", "C", "CE", "D"]
PARTNER_COMPANIES = ["ООО «Автологистика»", "ИП Сергеев А.П.", "АО «ТрансСиб»",
                     "ООО «РейсПро»", "ООО «ГрузЛайн»"]


def _rng(seed: int = config.SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_vendors(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Справочник водителей. Поля-идентификаторы заполняются в pii.inject (Часть 1)."""
    rows = []
    for i in range(n):
        rows.append({
            "driver_id": i + 1,
            "experience_years": int(rng.integers(0, 35)),
            "license_class": str(rng.choice(LICENSE_CLASSES)),
            "home_city": str(rng.choice([c[0] for c in CITIES])),
            "rating": round(float(rng.uniform(3.0, 5.0)), 2),
            "partner": str(rng.choice(PARTNER_COMPANIES)),
        })
    return pd.DataFrame(rows)


def generate_vehicles(n: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "vehicle_id": i + 1,
            "kind": str(rng.choice(VEHICLE_KINDS)),
            "capacity_t": float(rng.choice([5.0, 10.0, 20.0, 22.0])),
            "year": int(rng.integers(2005, 2025)),
            "mileage_km": int(rng.integers(20_000, 1_200_000)),
            "owner_id": int(rng.integers(1, 40)),
        })
    return pd.DataFrame(rows)


def generate_routes(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i, (src, dst, km, hours) in enumerate(CITIES):
        rows.append({
            "route_id": i + 1,
            "origin": src,
            "destination": dst,
            "distance_km": km,
            "planned_hours": hours,
            "road_type": str(rng.choice(["трасса", "региональная", "смешанная"])),
        })
    return pd.DataFrame(rows)


def generate_shipments(n: int, drivers: pd.DataFrame, vehicles: pd.DataFrame,
                       routes: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Таблица фактов: рейсы. Целевая метка — задержка (delayed).

    Логика задержки задана логистической моделью от наблюдаемых признаков:

        logit = -3.2
                + 1.2 * z(расстояние)         # дальше рейс — больше риск
                - 0.03 * z(стаж водителя)     # опытный водитель снижает риск
                + 0.04 * z(возраст машины)    # старая машина повышает риск
                + 0.6 * (зима: дек/янв/фев)
                + 0.6 * (груз: медикаменты/электроника — срочные и хрупкие)
                + 0.4 * (вес > 18 т)

    Коэффициенты подобраны по замеру (см. историю в README): цель — реалистичная
    доля задержек ~10-14% и ROC-AUC baseline 0.70-0.75. Первая версия складывала
    «риски» аддитивно с равномерным сравнением и давала AUC 0.56 — сигнала
    практически не было, из-за чего проверка полезности теряла смысл.
    Слишком сильные коэффициенты давали AUC 0.84 при доле задержек 60% —
    тоже нереалистично.

    Фактическое время считается от метки (задержка -> +15..90% времени): это
    означает, что `actual_hours` НЕЛЬЗЯ использовать как признак при оценке
    полезности — он утекает целевую метку. В src/evaluate.py он исключён.
    """
    start = date(2023, 1, 1)
    distance = routes["distance_km"].astype(float)
    distance_mean, distance_std = float(distance.mean()), float(distance.std(ddof=0)) or 1.0
    experience_mean = float(drivers["experience_years"].mean())
    experience_std = float(drivers["experience_years"].std(ddof=0)) or 1.0
    year_mean, year_std = float(vehicles["year"].mean()), float(vehicles["year"].std(ddof=0)) or 1.0

    rows = []
    for i in range(n):
        route = routes.iloc[int(rng.integers(0, len(routes)))]
        driver = drivers.iloc[int(rng.integers(0, len(drivers)))]
        vehicle = vehicles.iloc[int(rng.integers(0, len(vehicles)))]
        day = start + timedelta(days=int(rng.integers(0, 730)))
        weight = float(np.round(rng.uniform(1.0, 21.0), 1))
        cargo = str(rng.choice(CARGO_TYPES))

        logit = (
            -3.2
            + 1.2 * (float(route["distance_km"]) - distance_mean) / distance_std
            - 0.03 * (float(driver["experience_years"]) - experience_mean) / experience_std
            + 0.04 * (year_mean - float(vehicle["year"])) / year_std
            + 0.6 * (day.month in (12, 1, 2))
            + 0.6 * (cargo in ("медикаменты", "электроника"))
            + 0.4 * (weight > 18.0)
        )
        probability = float(1.0 / (1.0 + np.exp(-logit)))
        delayed = bool(rng.random() < probability)
        actual_hours = float(route["planned_hours"]) * (
            1.0 + (rng.uniform(0.15, 0.9) if delayed else rng.uniform(-0.1, 0.08))
        )

        rows.append({
            "shipment_id": i + 1,
            "driver_id": int(driver["driver_id"]),
            "vehicle_id": int(vehicle["vehicle_id"]),
            "route_id": int(route["route_id"]),
            "ship_date": day.isoformat(),
            "ship_month": day.month,
            "ship_weekday": day.weekday(),
            "cargo_type": cargo,
            "weight_t": weight,
            "order_priority": int(rng.integers(1, 4)),
            "planned_hours": float(route["planned_hours"]),
            "actual_hours": round(actual_hours, 2),
            "delayed": delayed,
        })
    return pd.DataFrame(rows)


def generate_payments(shipments: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Финансовая таблица: счёт и оплата по рейсу."""
    rows = []
    for row in shipments.itertuples(index=False):
        base = 18_000 + 22.0 * float(row.weight_t) * 10
        penalty = base * 0.07 if row.delayed else 0.0
        paid = bool(rng.random() < 0.94)
        rows.append({
            "payment_id": int(row.shipment_id),
            "shipment_id": int(row.shipment_id),
            "amount_rub": round(base, 2),
            "penalty_rub": round(penalty, 2),
            "paid": paid,
            "payment_days": int(rng.integers(1, 45)) if paid else None,
        })
    return pd.DataFrame(rows)


def build(n_shipments: int | None = None, seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Генерирует все пять таблиц схемы и сохраняет их в work/ (вне git)."""
    n = n_shipments or config.N_SHIPMENTS
    rng = _rng(seed)

    # Водителей и машин должно быть много: это справочники, и их размер влияет
    # на k-anonymity в Части 2. Один водитель на ~8 рейсов.
    n_drivers = max(60, n // 8)
    n_vehicles = max(40, n // 10)

    drivers = generate_vendors(n_drivers, rng)
    vehicles = generate_vehicles(n_vehicles, rng)
    routes = generate_routes(rng)
    shipments = generate_shipments(n, drivers, vehicles, routes, rng)
    payments = generate_payments(shipments, rng)

    tables = {
        "drivers": drivers,
        "vehicles": vehicles,
        "routes": routes,
        "shipments": shipments,
        "payments": payments,
    }
    os.makedirs(config.DATA_DIR, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(os.path.join(config.DATA_DIR, f"{name}.parquet"), index=False)
    return tables


def flat_dataset(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Плоская таблица для публикации и всех downstream-задач (Части 3-6).

    Реляционная схема нужна для генерации и проверки связей, но синтетические
    дочерние таблицы не несут осмысленных внешних ключей (генератор присваивает
    новые идентификаторы). Поэтому синтез и оценка полезности идут по
    денормализованному представлению: рейс + атрибуты водителя, машины и маршрута.

    Порядок колонок фиксирован — на него опираются генератор, нагрузки и отчёты.
    """
    shipments = tables["shipments"]
    flat = (
        shipments
        .merge(tables["drivers"][["driver_id", "experience_years", "rating"]], on="driver_id", how="left")
        .merge(tables["vehicles"][["vehicle_id", "year", "capacity_t"]], on="vehicle_id", how="left")
        .merge(tables["routes"][["route_id", "distance_km"]], on="route_id", how="left")
    )
    columns = [c for c in FLAT_COLUMNS if c in flat.columns]
    return flat[columns].copy()


# Колонки плоской таблицы: идентификатор (для связности), признаки, целевая метка.
FLAT_COLUMNS = [
    "shipment_id", "ship_date", "ship_month", "ship_weekday",
    "cargo_type", "weight_t", "order_priority",
    "planned_hours", "actual_hours", "delayed",
    "driver_id", "experience_years", "rating",
    "vehicle_id", "year", "capacity_t",
    "route_id", "distance_km",
]


def relationship_report(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Проверка целостности связей между таблицами (мультитабличная схема)."""
    rows = []
    pairs = [
        ("shipments", "driver_id", "drivers", "driver_id"),
        ("shipments", "vehicle_id", "vehicles", "vehicle_id"),
        ("shipments", "route_id", "routes", "route_id"),
        ("payments", "shipment_id", "shipments", "shipment_id"),
    ]
    for child, child_key, parent, parent_key in pairs:
        child_values = set(tables[child][child_key])
        parent_values = set(tables[parent][parent_key])
        rows.append({
            "связь": f"{child}.{child_key} -> {parent}.{parent_key}",
            "строк в дочерней": len(tables[child]),
            "уникальных ключей": len(child_values),
            "осиротевших ссылок": len(child_values - parent_values),
            "все родительские ключи задействованы": len(parent_values - child_values) == 0,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = build()
    print("Таблицы схемы:")
    for name, frame in data.items():
        print(f"  {name:12s} {frame.shape[0]:>6d} строк, {frame.shape[1]:>2d} колонок: {list(frame.columns)}")
    print()
    print(relationship_report(data).to_string(index=False))
    print()
    print(f"Доля задержек: {data['shipments']['delayed'].mean():.3f}")
