"""ЛР-7, Часть 2. Проверка качества эмбеддингов — не «получили и сохранили», а проверили.

Три независимые проверки:
  1. визуализация PCA с окраской по классу — различимы ли классы в пространстве;
  2. top-5 ближайших соседей по косинусу — осмысленны ли они содержательно;
  3. сопоставление с текстом (CLAP) — попадают ли объекты класса в top-k по запросу.

Результаты складываются в work/qc_*.json и work/figures/*.png, чтобы ноутбук и
тесты читали одни и те же числа.
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import config, audio_encoder


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")           # без интерактивного окна: ноутбук может выполняться без дисплея
    import matplotlib.pyplot as plt

    return plt


def pca_scatter(vectors: np.ndarray, labels: np.ndarray, path: str | None = None,
                max_points: int = 3000) -> dict:
    """PCA-проекция облака эмбеддингов с окраской по классу."""
    from sklearn.decomposition import PCA

    plt = _matplotlib()
    if len(vectors) > max_points:
        idx = np.random.default_rng(config.SEED).choice(len(vectors), max_points, replace=False)
        sample, labels = vectors[idx], labels[idx]
    else:
        sample = vectors

    coords = PCA(n_components=2, random_state=config.SEED).fit_transform(sample)
    fig, ax = plt.subplots(figsize=(9, 7))
    classes = np.unique(labels)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, max(len(classes), 2)))
    for color, cls in zip(colors, classes):
        mask = labels == cls
        ax.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.7, color=color, label=str(cls))
    ax.set_title("CLAP-эмбеддинги, проекция PCA (окраска по классу звука)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8, ncol=2, title="класс")
    fig.tight_layout()

    path = path or os.path.join(config.FIGURES_DIR, "pca_classes.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)

    # Насколько компактны классы: доля объяснённой дисперсии первых двух компонент.
    pca = PCA(n_components=min(50, len(sample)), random_state=config.SEED).fit(sample)
    return {
        "figure": path,
        "explained_variance_2d": float(pca.explained_variance_ratio_[:2].sum()),
        "explained_variance_50d": float(pca.explained_variance_ratio_[:50].sum()),
        "points": int(len(sample)),
    }


def nearest_neighbours(vectors: np.ndarray, labels: np.ndarray, names: np.ndarray,
                       k: int = 5, n_show: int = 5) -> dict:
    """Top-k ближайших соседей по косинусу для нескольких случайных объектов.

    Для L2-нормированных векторов косинус — это скалярное произведение
    (та же формула, что использует косинусный поиск).
    """
    sims = vectors @ vectors.T
    np.fill_diagonal(sims, -np.inf)                 # исключаем сам объект

    rng = np.random.default_rng(config.SEED)
    show_idx = rng.choice(len(vectors), size=min(n_show, len(vectors)), replace=False)
    examples = []
    agreements = []
    for i in show_idx:
        top = np.argsort(-sims[i])[:k]
        neighbour_labels = labels[top]
        agreement = float(np.mean(neighbour_labels == labels[i]))
        agreements.append(agreement)
        examples.append({
            "item_id": int(i),
            "classname": str(names[i]),
            "neighbours": [
                {"item_id": int(j), "classname": str(names[j]), "cosine": round(float(sims[i, j]), 4)}
                for j in top
            ],
            "label_agreement": agreement,
        })

    # Широкая оценка: среднее согласие метки с k соседями по всей выборке.
    k_broad = min(k, len(vectors) - 1)
    order = np.argsort(-sims, axis=1)[:, :k_broad]
    broad = float(np.mean(labels[order] == labels[:, None]))

    return {
        "k": k,
        "examples": examples,
        "mean_label_agreement_shown": float(np.mean(agreements)),
        "mean_label_agreement_all": broad,
    }


def text_retrieval(vectors: np.ndarray, names: np.ndarray, model=None, processor=None,
                   device: str | None = None, top_k: int = 5) -> dict:
    """Проверка «текстовый запрос -> объекты категории» (Часть 2, п.4).

    Для каждого класса считаем, какая доля из top-k ближайших к текстовому
    описанию объектов действительно этого класса.
    """
    queries = audio_encoder.text_queries()
    classes = list(queries)
    text_vectors = audio_encoder.embed_text([queries[c] for c in classes], model, processor, device)

    sims = vectors @ text_vectors.T                 # [N аудио, C классов]
    per_class = {}
    precisions = []
    for c_idx, cls in enumerate(classes):
        order = np.argsort(-sims[:, c_idx])[:top_k]
        hits = int(np.sum(names[order] == cls))
        precision = hits / top_k
        precisions.append(precision)
        per_class[cls] = {
            "query": queries[cls],
            "top_k": top_k,
            "hits": hits,
            "precision_at_k": round(precision, 3),
            "top_items": [str(x) for x in names[order]],
        }

    return {
        "per_class": per_class,
        "mean_precision_at_k": float(np.mean(precisions)),
        "classes_evaluated": len(classes),
    }


def run_all(vectors: np.ndarray, table) -> dict:
    """Прогоняет все три проверки и сохраняет сводку."""
    labels = table["class_id"].to_numpy()
    names = table["classname"].to_numpy()
    norm_ok, norm_mean = audio_encoder.check_normalized(vectors)

    report = {
        "embedding_dim": int(vectors.shape[1]),
        "vectors": int(vectors.shape[0]),
        "normalized_ok": norm_ok,
        "norm_mean": round(norm_mean, 6),
        "pca": pca_scatter(vectors, names),
        "neighbours": nearest_neighbours(vectors, labels, names),
        "text_retrieval": text_retrieval(vectors, names),
    }
    path = os.path.join(config.WORK_DIR, "qc_embeddings.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    return report
