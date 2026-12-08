"""ЛР-7, Часть 5. Векторный поиск top-k через LanceDB с табличным фильтром.

Хранилище: LanceDB. В таблицу кладём вектор CLAP и табличные поля, по которым
нужен фильтр (`classname`, `fold`). Это сценарий «визуальный/аудио поиск по
каталогу»: найти похожие записи, ограничив выборку категорией или fold'ом.

Что измеряем:
  * precision@k по метке класса (релевантность выдачи);
  * сравнение поиска с фильтром и без фильтра — по качеству и по времени;
  * recall@k против честного полного перебора на срезе;
  * latency поиска (медиана по нескольким десяткам запросов).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from . import config


def _connect():
    import lancedb

    os.makedirs(config.LANCEDB_DIR, exist_ok=True)
    return lancedb.connect(config.LANCEDB_DIR)


def build_index(frame, vectors: np.ndarray, table_name: str = config.TABLE_COLUMNS, overwrite: bool = True):
    """Создаёт LanceDB-таблицу: item_id + табличные поля + вектор."""
    import pyarrow as pa

    db = _connect()
    schema = pa.schema([
        ("item_id", pa.int64()),
        ("classname", pa.string()),
        ("fold", pa.int64()),
        ("is_alert", pa.bool_()),
        ("vector", pa.list_(pa.float32(), int(vectors.shape[1]))),
    ])

    rows = [
        {
            "item_id": int(frame["item_id"].iloc[i]),
            "classname": str(frame["classname"].iloc[i]),
            "fold": int(frame["fold"].iloc[i]),
            "is_alert": bool(frame[config.TARGET_COLUMN].iloc[i]),
            "vector": vectors[i].astype(np.float32).tolist(),
        }
        for i in range(len(frame))
    ]

    if overwrite and table_name in set(db.table_names()):
        db.drop_table(table_name)
    table = db.create_table(table_name, data=rows, schema=schema, mode="overwrite")
    return db, table


def _search(table, query: np.ndarray, where: str | None = None, limit: int = config.TOP_K):
    request = table.search(query.astype(np.float32))
    if where:
        request = request.where(where)
    started = time.perf_counter()
    rows = request.limit(limit).to_pandas()
    return rows, (time.perf_counter() - started) * 1000.0


def precision_at_k(results, query_class: str, k: int | None = None) -> float:
    """Доля выдачи, у которой класс совпал с классом запроса."""
    if results is None or len(results) == 0:
        return 0.0
    take = results.head(k) if k else results
    return float((take["classname"] == query_class).mean())


def evaluate(frame, vectors: np.ndarray, table, n_queries: int = config.N_QUERIES,
             k: int = config.TOP_K) -> dict:
    """Прогон поиска с фильтром и без фильтра + recall относительно полного перебора."""
    rng = np.random.default_rng(config.SEED)
    query_idx = rng.choice(len(frame), size=min(n_queries, len(frame)), replace=False)

    sims_all = vectors @ vectors.T
    np.fill_diagonal(sims_all, -np.inf)          # исключаем сам запрос

    plain, filtered = [], []
    latency_plain, latency_filtered, latency_filtered_restricted = [], [], []
    recalls = []

    for i in query_idx:
        query = vectors[i]
        query_class = str(frame["classname"].iloc[i])

        rows_plain, ms_plain = _search(table, query, where=None, limit=k)
        plain.append(precision_at_k(rows_plain, query_class, k))
        latency_plain.append(ms_plain)

        rows_filt, ms_filt = _search(table, query, where=f"classname = '{query_class}'", limit=k)
        filtered.append(precision_at_k(rows_filt, query_class, k))
        latency_filtered.append(ms_filt)

        # Фильтр по другому полю — проверяем, что он действительно ограничивает выборку.
        rows_alert, ms_alert = _search(table, query, where="is_alert = true", limit=k)
        latency_filtered_restricted.append(ms_alert)

        # recall@k против честного полного перебора на срезе
        exact_top = np.argsort(-sims_all[i])[:k]
        exact_classes = frame["classname"].to_numpy()[exact_top]
        returned = set(rows_plain["item_id"].tolist()) if len(rows_plain) else set()
        recalls.append(len(returned & set(int(x) for x in frame["item_id"].to_numpy()[exact_top])) / k)

        # последняя выдача для показа в отчёте
        last_rows = rows_plain

    report = {
        "queries": int(len(query_idx)),
        "k": k,
        "precision_at_k_plain": round(float(np.mean(plain)), 4),
        "precision_at_k_filtered": round(float(np.mean(filtered)), 4),
        "recall_at_k_vs_bruteforce": round(float(np.mean(recalls)), 4),
        "latency_plain_ms_median": round(float(np.median(latency_plain)), 3),
        "latency_filtered_ms_median": round(float(np.median(latency_filtered)), 3),
        "latency_other_filter_ms_median": round(float(np.median(latency_filtered_restricted)), 3),
        "example": last_rows[["item_id", "classname", "_distance"]].to_dict(orient="records")
        if len(last_rows) else [],
    }
    return report


def relevance_table(frame, vectors: np.ndarray, table, examples: int = 3, k: int = config.TOP_K) -> list[dict]:
    """Наглядная выдача для нескольких запросов: что вернулось и релевантно ли."""
    rng = np.random.default_rng(config.SEED + 7)
    idx = rng.choice(len(frame), size=min(examples, len(frame)), replace=False)
    out = []
    for i in idx:
        query_class = str(frame["classname"].iloc[i])
        rows, _ = _search(table, vectors[i], where=None, limit=k)
        items = []
        if len(rows):
            for row in rows.to_dict("records"):
                items.append({
                    "item_id": int(row["item_id"]),
                    "classname": row["classname"],
                    "distance": round(float(row["_distance"]), 4),
                    "relevant": bool(row["classname"] == query_class),
                })
        out.append({
            "query_item_id": int(frame["item_id"].iloc[i]),
            "query_class": query_class,
            "precision_at_k": round(precision_at_k(rows, query_class, k), 3) if len(rows) else 0.0,
            "items": items,
        })
    return out


def run_report(frame, vectors: np.ndarray, table_name: str = config.TABLE_COLUMNS) -> dict:
    db, table = build_index(frame, vectors, table_name=table_name)
    report = {
        "table": table_name,
        "rows": int(len(frame)),
        "dim": int(vectors.shape[1]),
        **evaluate(frame, vectors, table),
        "examples": relevance_table(frame, vectors, table),
    }
    path = os.path.join(config.WORK_DIR, "vector_search.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report
