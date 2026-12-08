"""ЛР-7. Автоматические проверки из задания + сводка метрик.

Проверяются три утверждения из требований к работе:
  1. join не потерял строки;
  2. эмбеддинги нормированы (норма близка к 1);
  3. три конфигурации посчитаны (AUC получены).

Плюс структурные проверки проекта и правила по утечке.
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


def _read(name: str) -> dict:
    path = os.path.join(config.WORK_DIR, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def check_project_structure() -> list[tuple[str, bool, str]]:
    def exists(*parts: str) -> bool:
        return os.path.exists(os.path.join(ROOT, *parts))

    return [
        ("README с вариантом и сценарием", exists("README.md"), "Часть 6"),
        ("requirements.txt с версиями", exists("requirements.txt"), "Оформление"),
        ("ноутбук отчёта", exists("lab7.ipynb"), "Оформление"),
        ("Часть 1: препроцессинг и кэш", exists("src", "audio_data.py"), "Часть 1"),
        ("Часть 2: энкодер", exists("src", "audio_encoder.py"), "Часть 2"),
        ("Часть 2: проверка качества эмбеддингов", exists("src", "quality.py"), "Часть 2"),
        ("Часть 3: join без утечки", exists("src", "join_modalities.py"), "Часть 3"),
        ("Часть 4: три конфигурации", exists("src", "models.py"), "Часть 4"),
        ("Часть 5: векторный поиск", exists("src", "vecsearch.py"), "Часть 5"),
        ("единый transform препроцессинга", _text_has("src/audio_data.py", "AUDIO_DURATION_SEC"), "Часть 1"),
        ("L2-нормировка эмбеддингов", _text_has("src/audio_encoder.py", "norm(dim=-1"), "Часть 2"),
        ("группировка сплита по clip_id", _text_has("src/join_modalities.py", "clip_id"), "Часть 3"),
        ("проверка числа строк после join", _text_has("src/join_modalities.py", "join потерял строки"), "Часть 3"),
        ("фильтр в векторном поиске", _text_has("src/vecsearch.py", ".where("), "Часть 5"),
        ("данные не коммитятся", _data_ignored(), "Часть 6"),
    ]


def _text_has(rel: str, needle: str) -> bool:
    path = os.path.join(ROOT, rel)
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as fh:
        return needle in fh.read()


def _data_ignored() -> bool:
    gitignore = os.path.join(ROOT, ".gitignore")
    if not os.path.exists(gitignore):
        return False
    with open(gitignore, "r", encoding="utf-8") as fh:
        return "data/" in fh.read()


def check_assertions() -> list[tuple[str, bool, str]]:
    """Три проверки из требований к оформлению работы."""
    join_report = _read("join_report.json")
    qc = _read("qc_embeddings.json")
    configs = _read("configs_report.json")

    checks: list[tuple[str, bool, str]] = []

    rows_preserved = bool(join_report.get("rows_preserved", False))
    detail = (f"{join_report.get('rows_before', '?')} -> {join_report.get('rows_after', '?')}"
              if join_report else "нет work/join_report.json")
    checks.append(("Проверка 1: join не потерял строки", rows_preserved if join_report else False, detail))

    norm_ok = bool(qc.get("normalized_ok", False))
    checks.append(("Проверка 2: эмбеддинги нормированы",
                   norm_ok if qc else False,
                   f"средняя норма {qc.get('norm_mean', '?')}" if qc else "нет work/qc_embeddings.json"))

    have_configs = bool(configs.get("configs"))
    aucs = [c.get("roc_auc", 0) for c in configs.get("configs", [])]
    checks.append(("Проверка 3: три конфигурации посчитаны",
                   have_configs and all(a for a in aucs) and len(aucs) == 3,
                   f"AUC={[round(a, 4) for a in aucs]}" if aucs else "нет work/configs_report.json"))

    checks.append(("Нет пересечения клипов train/test",
                   int(join_report.get("split", {}).get("clip_overlap", -1)) == 0,
                   f"пересечение {join_report.get('split', {}).get('clip_overlap', '?')}"))

    return checks


def print_metrics(join_report: dict, qc: dict, configs: dict, vec: dict) -> None:
    gain = configs.get("gain", {})
    print("## METRICS ##")
    print(f"N_ROWS={join_report.get('rows_after', 0)}")
    print(f"EMBEDDING_DIM={qc.get('embedding_dim', 0)}")
    print(f"EMBEDDINGS_NORMALIZED={str(bool(qc.get('normalized_ok', False)))}")
    print(f"JOIN_ROWS_PRESERVED={str(bool(join_report.get('rows_preserved', False)))}")
    print(f"AUC_TABULAR={gain.get('auc_tabular', 0):.4f}")
    print(f"AUC_AUDIO={gain.get('auc_audio', 0):.4f}")
    print(f"AUC_BOTH={gain.get('auc_both', 0):.4f}")
    print(f"MULTIMODAL_GAIN={gain.get('gain_abs', 0):+.4f}")
    print(f"MULTIMODAL_GAIN_REL_PCT={gain.get('gain_rel_pct', 0):+.2f}")
    print(f"TEXT_RETRIEVAL_PRECISION@{vec.get('k', config.TOP_K)}="
          f"{qc.get('text_retrieval', {}).get('mean_precision_at_k', 0):.4f}")
    print(f"NEIGHBOUR_LABEL_AGREEMENT={qc.get('neighbours', {}).get('mean_label_agreement_all', 0):.4f}")
    print(f"VECTOR_PRECISION@K={vec.get('precision_at_k_plain', 0):.4f}")
    print(f"VECTOR_RECALL@K={vec.get('recall_at_k_vs_bruteforce', 0):.4f}")
    print(f"SEARCH_LATENCY_MS={vec.get('latency_plain_ms_median', 0):.3f}")
    print(f"PREPROCESS_SEC={join_report.get('timing', {}).get('preprocess_sec', 0):.1f}")
    print(f"ENCODE_SEC={join_report.get('timing', {}).get('encode_sec', 0):.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="падать, если нет результатов прогона (work/*.json)")
    args = ap.parse_args()

    join_report = _read("join_report.json")
    qc = _read("qc_embeddings.json")
    configs = _read("configs_report.json")
    vec = _read("vector_search.json")

    groups = [
        ("1. Структура проекта", check_project_structure()),
        ("2. Проверки из задания", check_assertions()),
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
    if join_report and qc and configs and vec:
        print_metrics(join_report, qc, configs, vec)
        metrics_ready = True
    else:
        metrics_ready = False
        print("## METRICS ##")
        print("METRICS_READY=False  # сначала выполните ноутбук lab7.ipynb (есть work/*.json)")
        print(f"PRESENT={sorted(f for f in ('join_report.json','qc_embeddings.json','configs_report.json','vector_search.json') if _read(f))}")

    out = os.path.join(config.WORK_DIR, "check_requirements.json")
    summary = {
        "checks_total": total,
        "checks_failed": failed,
        "success_ratio": round((total - failed) / max(total, 1), 4),
        "metrics_ready": metrics_ready,
        "results": results,
    }
    os.makedirs(config.WORK_DIR, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    print(f"\nCHECKS_TOTAL={total} CHECKS_FAILED={failed}")
    if args.strict and not metrics_ready:
        return 2
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
