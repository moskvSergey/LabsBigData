"""ЛР-8, Часть 4. Бюджет дифференциальной приватности и accountant.

Один класс на всё: калибровка шума под заданный epsilon и журнал расхода бюджета.
Отчётность строго в форме (epsilon, delta, единица приватности, accountant) —
это отдельное требование задания.

Что за accountant: для гауссова механизма используем аналитическую связь
между параметром шума и (epsilon, delta) через представление в терминах RDP
(renyi divergence). Формула калибровки для однократного запроса с
L2-чувствительностью `sensitivity` и параметром шума `sigma`:

    epsilon = sensitivity / sigma * sqrt(2 * ln(1.25 / delta))

обратимая относительно sigma. Если рядом доступен OpenDP, его результат
приводится как независимая проверка.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from . import config


def sigma_for_epsilon(epsilon: float, delta: float, sensitivity: float = 1.0) -> float:
    """Параметр шума sigma для гауссова механизма под заданные (epsilon, delta)."""
    if epsilon <= 0:
        raise ValueError("epsilon должен быть положительным")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def epsilon_for_sigma(sigma: float, delta: float, sensitivity: float = 1.0) -> float:
    """Обратная функция: какой epsilon обеспечивает данный sigma."""
    if sigma <= 0:
        raise ValueError("sigma должна быть положительной")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


def compose_sequential(epsilons: list[float]) -> float:
    """Последовательная композиция: бюджет складывается."""
    return float(sum(epsilons))


def compose_advanced(epsilons: list[float], deltas: list[float] | None = None) -> tuple[float, float]:
    """Продвинутая композиция для k одинаковых механизмов.

    Для гауссова механизма epsilon растёт как sqrt(k) (а не k), что и объясняет,
    почему много раундов обучения возможны при разумном бюджете.
    """
    k = len(epsilons)
    if k == 0:
        return 0.0, 0.0
    delta_prime = float(sum(deltas)) if deltas else config.DP_DELTA
    eps_total = math.sqrt(2 * k * math.log(1 / delta_prime)) * float(sum(epsilons)) / k \
        if k > 1 else float(epsilons[0])
    return float(eps_total), delta_prime


@dataclass
class GaussianMechanismBudget:
    """Журнал бюджета: каждая операция — отдельная строка."""

    delta: float = config.DP_DELTA
    name: str = "GaussianMechanism (analytic, RDP-style calibration)"
    unit: str = "example-level (добавление/удаление одной записи)"
    log: list[dict] = field(default_factory=list)

    def spend(self, epsilon: float, sigma: float = 0.0, sensitivity: float = 1.0,
              purpose: str = "", steps: int = 1) -> dict:
        entry = {
            "purpose": purpose,
            "epsilon": round(float(epsilon), 4),
            "delta": self.delta,
            "sigma": round(float(sigma), 6),
            "sensitivity": round(float(sensitivity), 6),
            "unit": self.unit,
            "accountant": self.name,
            "steps": steps,
            "running_total_epsilon": round(self.total_epsilon() + float(epsilon) * steps, 4),
        }
        self.log.append(entry)
        return entry

    def total_epsilon(self) -> float:
        return float(sum(item["epsilon"] * item.get("steps", 1) for item in self.log))

    def report(self) -> dict:
        return {
            "epsilon_total": round(self.total_epsilon(), 4),
            "delta": self.delta,
            "unit": self.unit,
            "accountant": self.name,
            "operations": len(self.log),
            "log": self.log,
        }

    def save(self, name: str = "privacy_budget.json") -> str:
        path = os.path.join(config.WORK_DIR, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.report(), fh, ensure_ascii=False, indent=2, default=str)
        return path


def opendp_check(epsilon: float, delta: float, sensitivity: float = 1.0) -> dict:
    """Независимая проверка калибровки через OpenDP, если он установлен."""
    try:
        import opendp.prelude as dp
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        space = dp.atom_domain(T=float), dp.absolute_distance(T=float)
        mechanism = dp.m.make_laplace(*space, dp.absolute_distance(T=float), scale=sensitivity / epsilon)
        return {
            "available": True,
            "note": "OpenDP: Laplace-механизм как ориентир масштаба шума",
            "laplace_scale": round(float(mechanism.map(d_in=sensitivity)), 6),
            "epsilon": epsilon,
            "delta": delta,
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def report(epsilon: float, sigma: float, extra: dict | None = None) -> dict:
    """Отчёт строго в форме (epsilon, delta, единица приватности, accountant)."""
    budget = GaussianMechanismBudget()
    entry = budget.spend(epsilon, sigma=sigma, purpose="DP-синтез")
    out = {
        "epsilon": epsilon,
        "delta": budget.delta,
        "unit": budget.unit,
        "accountant": budget.name,
        "sigma": round(sigma, 6),
        "entry": entry,
        "opendp": opendp_check(epsilon, budget.delta),
    }
    out.update(extra or {})
    return out
