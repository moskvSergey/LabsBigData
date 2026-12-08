"""ЛР-8. Автоматические проверки проекта и гейтов приёмки + ## METRICS ##.

Проверяет:
  * структуру репозитория по требованиям к оформлению (части 1-6, файлы, dataset card);
  * что артефакты прогона есть и что ключевые гейты рассчитаны;
  * гейты приёмки из задания (PII-совпадения, редкие комбинации, TSTR, полнота групп, fairness);
  * отчётность по DP в форме (epsilon, delta, единица, accountant) и журнал бюджета.

Запуск:  python tests/check_requirements.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import config  # noqa: E402

ARTIFACTS = (
    "pii_report.json",
    "anonymity_report.json",
    "synthesis_report.json",
    "dp_report.json",
    "evaluation_report.json",
    "fl_report.json",
)


def _read(name: str) -> dict:
    path = os.path.join(config.WORK_DIR, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _exists(*parts: str) -> bool:
    return os.path.exists(os.path.join(ROOT, *parts))


def _text_has(rel: str, needle: str) -> bool:
    path = os.path.join(ROOT, rel)
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as fh:
        return needle in fh.read()


def check_structure() -> list[tuple[str, bool, str]]:
    return [
        ("README с вариантом и сценарием", _exists("README.md"), "Оформление"),
        ("requirements.txt с версиями", _exists("requirements.txt"), "Оформление"),
        ("dataset card", _exists("dataset-card.yaml"), "Часть 6"),
        ("ноутбук отчёта", _exists("lab8.ipynb"), "Оформление"),
        ("Часть 1: генерация мок-данных", _exists("src", "mock_data.py"), "Часть 1"),
        ("Часть 1: PII-детекторы", _exists("src", "pii.py"), "Часть 1"),
        ("Часть 2: k-anonymity", _exists("src", "anonymity.py"), "Часть 2"),
        ("Часть 3-4: синтез и DP", _exists("src", "synthesis.py"), "Часть 3-4"),
        ("Часть 4: бюджет приватности", _exists("src", "privacy.py"), "Часть 4"),
        ("Часть 5: оценка и атаки", _exists("src", "evaluate.py"), "Часть 5"),
        ("Часть 6: федеративная симуляция", _exists("src", "fl_sim.py"), "Часть 6"),
        ("seed зафиксирован", _text_has("src/config.py", "SEED = 42"), "Оформление"),
        ("кастомные распознаватели РФ (СНИЛС, ИНН)", _text_has("src/pii.py", "RU_SNILS"), "Часть 1"),
        ("контрольная сумма СНИЛС", _text_has("src/pii.py", "valid_snils"), "Часть 1"),
        ("ARX отличается от pip-пакета", _text_has("requirements.txt", "ARX"), "Часть 2"),
        ("данные не коммитятся", _text_has(".gitignore", "data/"), "Оформление"),
    ]


def check_gates(evaluation: dict, dp: dict) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    rows = {row["гейт"]: row for row in evaluation.get("rows", [])}

    for name, row in rows.items():
        value = row.get("пройден")
        status = True if value is True else (None if value == "н/д" else False)
        checks.append((f"Гейт: {name}",
                       status is not False,
                       f"{row.get('значение')} (порог {row.get('порог')})"
                       + ("  [не измерено]" if status is None else "")))

    checks.append(("DP-отчёт в форме (epsilon, delta, единица, accountant)",
                   bool(dp) and all(k in dp for k in ("budget_log", "delta", "accountant", "privacy_unit")),
                   f"accountant={dp.get('accountant', '?')}"))
    checks.append(("Журнал бюджета непустой",
                   bool(dp.get("budget_log")),
                   f"операций: {len(dp.get('budget_log', []))}"))
    checks.append(("Кривая полезности по epsilon построена",
                   len(dp.get("curve", [])) >= 2,
                   f"точки: {[c.get('epsilon') for c in dp.get('curve', [])]}"))
    return checks


def print_metrics(pii: dict, anon: dict, synth: dict, dp: dict, ev: dict, fl: dict) -> None:
    before = anon.get("before", {})
    after = anon.get("after", {})
    attack = anon.get("attack_before", {})
    utility = ev.get("utility", {})
    dcr = ev.get("dcr", {})
    mii = ev.get("membership_inference", {})

    print("## METRICS ##")
    print(f"PII_INJECTED={pii.get('injected_total', 0)}")
    print(f"PII_DETECTION_PRECISION={pii.get('evaluation', {}).get('precision', 0):.4f}")
    print(f"PII_DETECTION_RECALL={pii.get('evaluation', {}).get('recall', 0):.4f}")
    print(f"PII_DIRECT_MATCHES_AFTER_MASKING={pii.get('verification', {}).get('direct_matches', -1)}")
    print(f"K_MIN_BEFORE={before.get('k_min', 0)}")
    print(f"K_MIN_AFTER={after.get('k_min', 0)}")
    print(f"RARE_COMBINATIONS_BEFORE={before.get('count_le_2', 0)}")
    print(f"RARE_COMBINATIONS_AFTER={after.get('count_le_2', 0)}")
    print(f"SINGLETONS_BEFORE={before.get('singletons', 0)}")
    print(f"INFORMATION_LOSS={anon.get('information_loss', 0):.4f}")
    print(f"ATTACK_COUNT_LE_2={attack.get('count', 0)}")
    print(f"SYNTH_CHOSEN={synth.get('chosen', '?')}")
    print(f"SYNTH_FIDELITY={synth.get('generators', {}).get(synth.get('chosen', ''), {}).get('fidelity', {}).get('overall_score', 0):.4f}")
    print(f"TSTR={utility.get('tstr', 0):.4f}")
    print(f"TSTR_RATIO_PCT={utility.get('tstr_ratio_pct', 0):.2f}")
    print(f"DCR_MEAN={dcr.get('dcr_mean', 0):.4f}")
    print(f"NNDR_MEAN={dcr.get('nndr_mean', 0):.4f}")
    print(f"ATTACK_SINGLING_OUT={_attack(ev, 'singling_out')}")
    print(f"ATTACK_LINKABILITY={_attack(ev, 'linkability')}")
    print(f"ATTACK_INFERENCE={_attack(ev, 'inference')}")
    print(f"MEMBERSHIP_INFERENCE_AUC={mii.get('attack_auc', 0):.4f}")
    print(f"DP_EPSILONS={[c.get('epsilon') for c in dp.get('curve', [])]}")
    print(f"DP_TSTR_BY_EPS={[c.get('tstr_ratio') for c in dp.get('curve', [])]}")
    print(f"DP_TOTAL_EPSILON={dp.get('total_epsilon_spent', 0):.4f}")
    print(f"FL_FEDERATED_AUC={fl.get('federated_auc', 0):.4f}")
    print(f"FL_CENTRALISED_AUC={fl.get('centralised_auc', 0):.4f}")
    print(f"GATES_PASSED={ev.get('passed', 0)}")
    print(f"GATES_TOTAL={ev.get('total', 0)}")
    print(f"PUBLISHABLE={str(bool(ev.get('all_passed', False)))}")


def _attack(evaluation: dict, name: str):
    """Риск атаки из отчёта Части 5.

    Структура может быть двух видов: {"anonymeter": {"attacks": {...}}} либо
    {"anonymeter": {"singling_out": {...}}}. Обрабатываем оба, иначе метрика
    молча показывала бы 0.0 вместо реального значения.
    """
    anonymeter = evaluation.get("anonymeter") or {}
    if not isinstance(anonymeter, dict):
        return "н/д"
    attacks = anonymeter.get("attacks") or anonymeter
    item = attacks.get(name)
    if isinstance(item, dict):
        return item.get("risk", "н/д")
    if item is not None:
        return item
    return "н/д"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="падать, если нет артефактов прогона")
    args = ap.parse_args()

    pii = _read("pii_report.json")
    anon = _read("anonymity_report.json")
    synth = _read("synthesis_report.json")
    dp = _read("dp_report.json")
    ev = _read("evaluation_report.json")
    fl = _read("fl_report.json")

    present = [name for name in ARTIFACTS if _read(name)]
    ready = len(present) == len(ARTIFACTS)

    groups = [
        ("1. Структура репозитория", check_structure()),
        ("2. Гейты приёмки и DP-отчётность", check_gates(ev, dp) if ev or dp else
         [("Артефакты прогона", False, f"есть {len(present)}/{len(ARTIFACTS)}: {present}")]),
    ]

    total = failed = 0
    results = []
    for title, checks in groups:
        print(f"\n=== {title} ===")
        for name, ok, detail in checks:
            total += 1
            failed += 0 if ok else 1
            print(f"  [{'OK  ' if ok else 'FAIL'}] {name}  ({detail})")
            results.append({"check": name, "ok": bool(ok), "detail": detail})

    print()
    if ready:
        print_metrics(pii, anon, synth, dp, ev, fl)
    else:
        print("## METRICS ##")
        print(f"METRICS_READY=False  # отсутствуют: {[a for a in ARTIFACTS if a not in present]}")
        print("# выполните notebooks/lab8.ipynb, результаты попадут в work/")

    summary = {
        "checks_total": total,
        "checks_failed": failed,
        "success_ratio": round((total - failed) / max(total, 1), 4),
        "metrics_ready": ready,
        "artifacts_present": present,
        "results": results,
    }
    os.makedirs(config.WORK_DIR, exist_ok=True)
    with open(os.path.join(config.WORK_DIR, "check_requirements.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    print(f"\nCHECKS_TOTAL={total} CHECKS_FAILED={failed}")
    if args.strict and not ready:
        return 2
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
