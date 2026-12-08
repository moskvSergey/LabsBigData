"""ЛР-8. Полный прогон всех частей и сборка отчётов в work/.

Запуск:  python -m src.run_all
Переменные: LAB8_N (число рейсов), LAB8_CTGAN_EPOCHS, LAB8_DP_EPOCHS, LAB8_FL_ROUNDS.

Ноутбук вызывает те же функции: отчёт в work/ — единый источник чисел для
README, dataset card и автотестов.

Порядок: Часть 1 (PII) → Часть 2 (k-anonymity) → Часть 3 (синтез) →
Часть 4 (DP и журнал бюджета) → Часть 5 (оценка и гейты) → Часть 6 (dataset card + FL).
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd

from . import anonymity, config, evaluate, fl_sim, mock_data, pii, privacy, synthesis


def set_seed(seed: int = config.SEED) -> None:
    """Фиксирует seed во всех библиотеках, влияющих на результат.

    Нужно потому, что SDV 2.2 не принимает random_state в `sample`, поэтому
    воспроизводимость обеспечивается глобальными seed'ами.
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


def run(n_shipments: int | None = None, with_ctgan: bool = True,
        with_multi_table: bool = True, with_fl: bool = True) -> dict:
    set_seed()
    timings: dict[str, float] = {}
    n_shipments = n_shipments or config.N_SHIPMENTS

    # --- Часть 1: мок-данные + PII ---
    started = time.perf_counter()
    tables = mock_data.build(n_shipments)
    timings["mock_data_sec"] = round(time.perf_counter() - started, 2)

    relations = mock_data.relationship_report(tables)
    drivers_with_pii, injection = pii.inject_pii(tables["drivers"])
    tables_with_pii = {**tables, "drivers": drivers_with_pii}

    started = time.perf_counter()
    pii_report = pii.run(tables_with_pii, injection, original_tables=tables_with_pii)
    timings["pii_sec"] = round(time.perf_counter() - started, 2)
    masked_tables = pii_report.pop("masked_tables", tables)

    # --- Часть 2: k-anonymity ---
    started = time.perf_counter()
    anonymity_report = anonymity.run(masked_tables["drivers"])
    timings["anonymity_sec"] = round(time.perf_counter() - started, 2)

    # Плоская таблица для публикации и всех downstream-задач (Части 3-6):
    # синтетические дочерние таблицы не несут осмысленных внешних ключей,
    # поэтому синтез и оценка полезности идут по денормализованному представлению.
    flat = mock_data.flat_dataset({**masked_tables, "shipments": tables["shipments"]})

    # --- Часть 3: синтез ---
    started = time.perf_counter()
    synthetic_values = {item["value"] for item in injection.labels}
    synthesis_report = synthesis.compare_generators(flat, injection_values=synthetic_values,
                                                    n_rows=n_shipments)
    timings["synthesis_sec"] = round(time.perf_counter() - started, 2)

    multi_table = {}
    if with_multi_table:
        started = time.perf_counter()
        # Мультитабличный синтез идёт по нормализованной схеме (там сохраняются
        # связи), а одиночный синтез и оценка — по плоской таблице.
        multi_table = synthesis.multi_table_synthesis(
            {**masked_tables, "shipments": tables["shipments"]}
        )
        timings["multi_table_sec"] = round(time.perf_counter() - started, 2)

    # --- Часть 4: DP и бюджет ---
    started = time.perf_counter()
    # epsilon_curve сам ведёт журнал бюджета (см. synthesis.epsilon_curve);
    # здесь он читается из отчёта, чтобы не было двух независимых журналов.
    dp_report = synthesis.epsilon_curve(flat, evaluate.utility)
    timings["dp_sec"] = round(time.perf_counter() - started, 2)

    # --- Часть 5: оценка качества и приватности ---
    started = time.perf_counter()
    chosen = synthesis_report["chosen"]
    synthetic_best = pd.read_parquet(os.path.join(config.DATA_DIR, f"synthetic_{chosen}.parquet"))

    # Атаки запускаются один раз и попадают в отчёт Части 5 (иначе таблицу гейтов
    # нельзя обосновать — в ней три строки про атаки).
    attacks = evaluate.anonymeter_attacks(synthetic_best, flat)
    evaluation = evaluate.gates(
        synthetic_best, flat, injection_values=synthetic_values,
        anonymity_report={**anonymity_report, "anonymeter": attacks},
        utility_report=evaluate.utility(synthetic_best, flat),
    )
    evaluation["anonymeter"] = attacks
    evaluation["membership_inference"] = evaluate.membership_inference(synthetic_best, flat)
    with open(os.path.join(config.WORK_DIR, "evaluation_report.json"), "w", encoding="utf-8") as fh:
        json.dump(evaluation, fh, ensure_ascii=False, indent=2, default=str)
    timings["evaluation_sec"] = round(time.perf_counter() - started, 2)

    # --- Часть 6: федеративная альтернатива ---
    fl_report = {}
    if with_fl:
        started = time.perf_counter()
        fl_report = fl_sim.federated(tables, flat=flat)
        timings["fl_sec"] = round(time.perf_counter() - started, 2)

    flat.to_parquet(os.path.join(config.DATA_DIR, "flat_dataset.parquet"), index=False)

    # --- Сводка ---
    summary = {
        "variant": config.VARIANT,
        "domain": config.DOMAIN,
        "scenario": config.SCENARIO,
        "n_shipments": n_shipments,
        "timings": timings,
        "relations_ok": bool(relations["осиротевших ссылок"].sum() == 0),
        "delay_rate": round(float(flat[config.TARGET_COLUMN].mean()), 4),
        "pii": {
            "injected": pii_report["injected_total"],
            "precision": pii_report["evaluation"]["precision"],
            "recall": pii_report["evaluation"]["recall"],
            "direct_matches": pii_report["verification"]["direct_matches"],
            "presidio": pii_report["presidio_available"],
        },
        "anonymity": {
            "k_min_before": anonymity_report["before"]["k_min"],
            "k_min_after": anonymity_report["after"]["k_min"],
            "rare_before": anonymity_report["before"]["count_le_2"],
            "rare_after": anonymity_report["after"]["count_le_2"],
            "information_loss": anonymity_report["information_loss"],
        },
        "synthesis": {
            "chosen": chosen,
            "fidelity": synthesis_report["generators"][chosen]["fidelity"]["overall_score"],
            "ctgan_fidelity": synthesis_report["generators"].get("ctgan", {}).get("fidelity", {}).get("overall_score"),
            "multi_table": bool(multi_table.get("relational_preserved", False)),
        },
        "dp": {
            "epsilons": [c["epsilon"] for c in dp_report["curve"]],
            "tstr_ratio": [c["tstr_ratio"] for c in dp_report["curve"]],
            "total_epsilon": dp_report["total_epsilon_spent"],
            "accountant": dp_report["accountant"],
        },
        "evaluation": {
            "gates_passed": evaluation["passed"],
            "gates_total": evaluation["total"],
            "tstr_ratio_pct": evaluation["utility"]["tstr_ratio_pct"],
            "dcr_mean": evaluation["dcr"]["dcr_mean"],
            "membership_auc": evaluation["membership_inference"]["attack_auc"],
            "publishable": evaluation["all_passed"],
        },
        "fl": {
            "federated_auc": fl_report.get("federated_auc"),
            "centralised_auc": fl_report.get("centralised_auc"),
            "clients": fl_report.get("clients"),
        },
    }

    with open(os.path.join(config.WORK_DIR, "run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
    relations.to_parquet(os.path.join(config.WORK_DIR, "relations.parquet"), index=False)
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
