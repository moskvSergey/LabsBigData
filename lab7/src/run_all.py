"""ЛР-7. Полный прогон всех частей (без ноутбука) и сборка отчётов.

Запуск:  python -m src.run_all
Переменные: LAB7_N_MAX — размер среза (0 = весь датасет).

Этот скрипт делает то же, что ячейки ноутбука: считает отчёты в work/*.json,
на которые опираются tests/check_requirements.py и README.
"""

from __future__ import annotations

import json
import os
import time

from . import audio_data, audio_encoder, config, join_modalities, models, quality, vecsearch


def run(n_max: int | None = None, with_quality: bool = True, with_search: bool = True) -> dict:
    timings: dict[str, float] = {}

    # --- Часть 1: данные и препроцессинг ---
    started = time.perf_counter()
    table = audio_data.build_metadata(n_max)
    timings["metadata_sec"] = round(time.perf_counter() - started, 1)

    started = time.perf_counter()
    table = audio_data.preprocess(table)
    timings["preprocess_sec"] = round(time.perf_counter() - started, 1)

    started = time.perf_counter()
    audio = audio_data.load_audio_matrix(table)
    timings["decode_sec"] = round(time.perf_counter() - started, 1)

    # --- Часть 2: эмбеддинги ---
    started = time.perf_counter()
    vectors = audio_encoder.embed_audio(audio)
    timings["encode_sec"] = round(time.perf_counter() - started, 1)
    norm_ok, norm_mean = audio_encoder.check_normalized(vectors)

    if with_quality:
        quality.run_all(vectors, table)

    # --- Часть 3: join и сплит ---
    merged = join_modalities.join_modalities(table, vectors)
    idx_train, idx_test = join_modalities.grouped_split(merged)
    split = join_modalities.describe_split(merged, idx_train, idx_test)
    join_report = {
        "rows_before": int(len(table)),
        "rows_after": int(len(merged)),
        "rows_preserved": bool(len(merged) == len(table)),
        "embedding_dim": int(vectors.shape[1]),
        "normalized_ok": norm_ok,
        "norm_mean": round(norm_mean, 6),
        "split": split,
        "leakage_protection": join_modalities.leakage_notes(),
        "timing": timings,
        "manifest": audio_data.write_manifest(table, {
            "preprocess_sec": timings["preprocess_sec"],
            "encode_sec": timings["encode_sec"],
            "rows_after_join": int(len(merged)),
        }),
    }
    join_modalities.save_report(join_report)

    # --- Часть 4: три конфигурации ---
    configs_report = models.run_report(merged, idx_train, idx_test)

    # --- Часть 5: векторный поиск ---
    if with_search:
        vecsearch.run_report(merged, vectors)

    summary = {
        "timings": timings,
        "rows": int(len(merged)),
        "gain": configs_report.get("gain"),
        "split": split,
    }
    with open(os.path.join(config.WORK_DIR, "run_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
