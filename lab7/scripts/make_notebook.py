"""Генератор ноутбука отчёта ЛР-7 (lab7.ipynb).
Запуск:  python scripts/make_notebook.py
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


CELLS = [
    md(
        "# Лабораторная работа 7. Мультимодальный датасет — картинки и таблица\n\n"
        "**Вариант:** последняя цифра зачётки — **8**\n"
        "**Датасет варианта 8:** аудиодатасет UrbanSound8K (медиа — аудио, табличная часть — класс, fold),\n"
        "зеркало `MahiA/UrbanSound8K`\n"
        "**Медиа-энкодер:** **CLAP** (`laion/clap-htsat-unfused`) — аудио-текстовый энкодер\n"
        "**Бизнес-сценарий:** автомодерация объявлений (выявление записей, требующих внимания оператора)\n"
        "**Целевая задача:** бинарная классификация `is_alert` — звук требует внимания оператора\n\n"
        "### Почему CLAP, а не визуальный CLIP\n\n"
        "Задание предлагает CLIP, но **вариант 8 по таблице — аудиодатасет**. В самой таблице задания\n"
        "для аудио-вариантов указан путь «аудио-эмбеддинги (CLAP)». CLAP даёт ровно ту функциональность,\n"
        "которая требуется критериями: замороженный батчевый энкодер, L2-нормированные векторы,\n"
        "сопоставление аудио с текстовым запросом, векторный поиск top-k с фильтром.\n\n"
        "### Воспроизводимость\n\n"
        "Все шаги кэшируются: `work/cache/` (признаки, аудио-матрица, эмбеддинги),\n"
        "`data/clips/` (скачанные wav). Повторный запуск ноутбука не пересчитывает энкодер."
    ),
    code(
        "import os, sys, json, warnings\n"
        "from pathlib import Path\n"
        "\n"
        "ROOT = Path.cwd()\n"
        "if ROOT.name != 'lab7':\n"
        "    for cand in (ROOT / 'lab7', ROOT.parent / 'lab7'):\n"
        "        if cand.is_dir():\n"
        "            ROOT = cand; break\n"
        "os.chdir(ROOT); sys.path.insert(0, str(ROOT))\n"
        "warnings.filterwarnings('ignore')\n"
        "\n"
        "import numpy as np, pandas as pd\n"
        "from src import config, audio_data, audio_encoder, quality, join_modalities, models, vecsearch\n"
        "pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)\n"
        "print('каталог:', ROOT)\n"
        "print('датасет:', audio_data.DATASET_NAME, '| энкодер:', config.CLAP_MODEL_NAME)\n"
        "print('срез N_MAX:', config.N_MAX, '(0 = весь датасет)')\n"
        "print('устройство:', audio_encoder.default_device())"
    ),
    md("## Часть 1. Декодирование и препроцессинг\n\n"
       "Единая длина 4 с при 48 кГц, единый transform для энкодинга и инференса, кэш признаков."),
    code(
        "table = audio_data.build_metadata()\n"
        "print('строк в срезе:', len(table), '| классов:', table['class_id'].nunique())\n"
        "print('fold\\'ы:', sorted(table['fold'].unique()), '| уникальных клипов:', table['clip_id'].nunique())\n"
        "print('доля целевой метки is_alert:', round(table['is_alert'].mean(), 4))\n"
        "table[['path', 'fold', 'clip_id', 'class_id', 'classname', 'is_alert']].head()"
    ),
    code(
        "table = audio_data.preprocess(table)\n"
        "print('табличные признаки:')\n"
        "print(table[['item_id', 'classname', 'is_alert'] + config.TABULAR_COLUMNS].head().to_string(index=False))\n"
        "print()\n"
        "print('описательные статистики признаков сигнала:')\n"
        "table[config.TABULAR_COLUMNS].describe().round(3)"
    ),
    code(
        "audio = audio_data.load_audio_matrix(table)\n"
        "print('матрица аудио:', audio.shape, '=', round(audio.shape[1] / config.AUDIO_SAMPLING_RATE, 2), 'с на клип')\n"
        "print('тип:', audio.dtype, '| диапазон:', round(float(audio.min()), 3), '..', round(float(audio.max()), 3))\n"
        "print('долей нулевых клипов (не скачались):', int((np.abs(audio).sum(axis=1) == 0).sum()))"
    ),
    code(
        "report = audio_data.write_manifest(table)\n"
        "print('манифест среза записан:', report)\n"
        "print(json.dumps(json.load(open(report, encoding='utf-8')), ensure_ascii=False, indent=2))"
    ),
    md(
        "### Вывод по Части 1\n\n"
        "Все клипы приведены к 4 с / 48 кГц; тот же transform используется при получении эмбеддингов\n"
        "и при инференсе — это требование критерия «одинаковый transform». Признаки сигнала (RMS, ZCR,\n"
        "спектральный центроид, полоса, rolloff) образуют табличную модальность: это не метки классов,\n"
        "а характеристики самого сигнала, поэтому утечки через них нет."
    ),
    md("## Часть 2. Эмбеддинги в батчах и проверка их качества\n\n"
       "CLAP заморожен, векторы L2-нормируются. Проверка качества — три независимых способа."),
    code(
        "vectors = audio_encoder.embed_audio(audio)\n"
        "ok, mean_norm = audio_encoder.check_normalized(vectors)\n"
        "print('форма:', vectors.shape, '| размерность:', vectors.shape[1])\n"
        "print(f'нормы близки к 1: {ok} (средняя норма {mean_norm:.6f})')\n"
        "assert ok, 'эмбеддинги не нормированы!'"
    ),
    code(
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "sys.path.insert(0, str(ROOT / 'src'))\n"
        "\n"
        "from src.quality import pca_scatter\n"
        "pca_info = pca_scatter(vectors, table['classname'].to_numpy())\n"
        "print('PCA:', pca_info)\n"
        "from IPython.display import Image, display\n"
        "display(Image(filename=pca_info['figure']))"
    ),
    code(
        "neighbours = quality.nearest_neighbours(vectors, table['class_id'].to_numpy(), table['classname'].to_numpy())\n"
        "print('Среднее согласие метки с k соседями по всей выборке:',\n"
        "      round(neighbours['mean_label_agreement_all'], 4))\n"
        "print('Случайный уровень:', round(1 / table['class_id'].nunique(), 4))\n"
        "print()\n"
        "for example in neighbours['examples'][:3]:\n"
        "    print(f\"объект {example['item_id']} ({example['classname']}) -> \"\n"
        "          f\"согласие {example['label_agreement']:.2f}\")\n"
        "    for item in example['neighbours']:\n"
        "        print(f\"    {item['classname']:20s} cosine={item['cosine']:.4f}\")"
    ),
    code(
        "retrieval = quality.text_retrieval(vectors, table['classname'].to_numpy())\n"
        "print(f\"Средняя точность@5 текстового запроса: {retrieval['mean_precision_at_k']:.4f} \"\n"
        "      f\"(случайно ~{config.TOP_K / table['class_id'].nunique():.3f})\")\n"
        "print()\n"
        "for cls, info in list(retrieval['per_class'].items())[:5]:\n"
        "    print(f\"  {cls:20s} precision@5={info['precision_at_k']:.2f}  top: {info['top_items'][:5]}\")"
    ),
    code(
        "qc_report = quality.run_all(vectors, table)\n"
        "print('Сводка отчёта качества:')\n"
        "for key in ('embedding_dim', 'vectors', 'normalized_ok', 'norm_mean'):\n"
        "    print(f'  {key}: {qc_report[key]}')\n"
        "print('  explained_variance_2d:', qc_report['pca']['explained_variance_2d'])"
    ),
    md(
        "### Вывод по Части 2\n\n"
        "Энкодер различает классы: согласие метки с k ближайшими соседями кратно превышает случайный\n"
        "уровень, а текстовые описания классов попадают в объекты своего класса существенно чаще\n"
        "случайного. Значит, эмбеддинги осмысленны, а не просто «получены и сохранены»."
    ),
    md("## Часть 3. Join эмбеддингов с табличными признаками без утечки"),
    code(
        "merged = join_modalities.join_modalities(table, vectors)\n"
        "print('строк до join:', len(table), '| после join:', len(merged))\n"
        "assert len(merged) == len(table), 'join потерял строки!'\n"
        "print('размерности: таблица', len(config.TABULAR_COLUMNS),\n"
        "      '| эмбеддинг', len(config.AUDIO_COLUMNS),\n"
        "      '| вместе', len(config.TABULAR_COLUMNS) + len(config.AUDIO_COLUMNS))\n"
        "print('пропуски в эмбеддингах:', int(merged[config.AUDIO_COLUMNS].isna().sum().sum()))"
    ),
    code(
        "idx_train, idx_test = join_modalities.grouped_split(merged)\n"
        "split = join_modalities.describe_split(merged, idx_train, idx_test)\n"
        "for key, value in split.items():\n"
        "    print(f'  {key:20s} {value}')\n"
        "print()\n"
        "print('Защита от утечки:')\n"
        "for note in join_modalities.leakage_notes():\n"
        "    print('  -', note)"
    ),
    md(
        "### Вывод по Части 3\n\n"
        "Join выполнен по `item_id` с проверкой числа строк — потери нет. Разделение train/test\n"
        "**групповое по `clip_id`**: один исходный клип UrbanSound8K нарезан на фрагменты, и без\n"
        "группировки фрагменты одного клипа попали бы в обе выборки. Это главный риск утечки в этом\n"
        "датасете, и он закрыт. Все probe-модели обучаются только на train."
    ),
    md("## Часть 4. Обучение и сравнение трёх конфигураций"),
    code(
        "results = models.run_all_configs(merged, idx_train, idx_test)\n"
        "results[['name', 'n_features', 'roc_auc', 'average_precision', 'f1', 'fit_sec']]"
    ),
    code(
        "gain = models.multimodal_gain(results)\n"
        "print('Прирост мультимодальности:')\n"
        "for key, value in gain.items():\n"
        "    print(f'  {key:20s} {value}')"
    ),
    code(
        "stability = models.seed_stability(merged, idx_train, idx_test)\n"
        "print('Стабильность по seed (не должен переворачиваться):')\n"
        "print(stability[['seed', 'auc_tabular', 'auc_audio', 'auc_both', 'gain_abs', 'best_single_name']].to_string(index=False))\n"
        "print()\n"
        "print(f\"разброс прироста: {stability['gain_abs'].min():+.4f} .. {stability['gain_abs'].max():+.4f}\")"
    ),
    code(
        "configs_report = models.run_report(merged, idx_train, idx_test)\n"
        "print('Вывод:', 'мультимодальность даёт прирост' if configs_report['gain']['gain_abs'] > 0\n"
        "      else 'таблица справляется сама — прирост отсутствует')\n"
        "print(f\"прирост: {configs_report['gain']['gain_abs']:+.4f} ROC-AUC \"\n"
        "      f\"({configs_report['gain']['gain_rel_pct']:+.2f}%) относительно ''{configs_report['gain']['best_single_name']}''\")"
    ),
    md("## Часть 5. Векторный поиск top-k через LanceDB с фильтром"),
    code(
        "db, lance_table = vecsearch.build_index(merged, vectors)\n"
        "print('таблица LanceDB:', config.TABLE_COLUMNS, '| строк:', lance_table.count_rows(), '| размерность:', vectors.shape[1])\n"
        "print('схема:', lance_table.schema)"
    ),
    code(
        "query = vectors[0]\n"
        "query_class = merged['classname'].iloc[0]\n"
        "plain, ms_plain = vecsearch._search(lance_table, query, where=None, limit=config.TOP_K)\n"
        "filtered, ms_filtered = vecsearch._search(lance_table, query, where=f\"classname = '{query_class}'\", limit=config.TOP_K)\n"
        "print(f\"запрос: класс '{query_class}'\")\n"
        "print(f\"без фильтра ({ms_plain:.1f} мс): precision@5 = {vecsearch.precision_at_k(plain, query_class):.2f}\")\n"
        "print(plain[['item_id', 'classname', '_distance']].to_string(index=False))\n"
        "print()\n"
        "print(f\"с фильтром ({ms_filtered:.1f} мс): precision@5 = {vecsearch.precision_at_k(filtered, query_class):.2f}\")\n"
        "print(filtered[['item_id', 'classname', '_distance']].to_string(index=False))"
    ),
    code(
        "search_report = vecsearch.run_report(merged, vectors)\n"
        "print('Оценка релевантности и стоимость:')\n"
        "for key in ('queries', 'k', 'precision_at_k_plain', 'precision_at_k_filtered',\n"
        "            'recall_at_k_vs_bruteforce', 'latency_plain_ms_median', 'latency_filtered_ms_median'):\n"
        "    print(f'  {key:32s} {search_report[key]}')\n"
        "print()\n"
        "print('Примеры выдачи с оценкой релевантности:')\n"
        "for example in search_report['examples'][:2]:\n"
        "    print(f\"  запрос: {example['query_class']} (precision@5={example['precision_at_k']})\")\n"
        "    for item in example['items']:\n"
        "        print(f\"    {'✓' if item['relevant'] else '✗'} {item['classname']:20s} distance={item['distance']:.4f}\")"
    ),
    md("## Часть 6. Отчёт с выводами"),
    code(
        "summary = json.load(open('work/run_summary.json', encoding='utf-8'))\n"
        "print(json.dumps(summary, ensure_ascii=False, indent=2))"
    ),
    code(
        "print('=' * 72)\n"
        "print('ОТВЕТ НА ГЛАВНЫЙ ВОПРОС: где мультимодальность дала прирост')\n"
        "print('=' * 72)\n"
        "gain = configs_report['gain']\n"
        "print(f\"Таблица (признаки сигнала):      ROC-AUC = {gain['auc_tabular']:.4f}\")\n"
        "print(f\"Аудио (CLAP-эмбеддинг):          ROC-AUC = {gain['auc_audio']:.4f}\")\n"
        "print(f\"Обе модальности:                 ROC-AUC = {gain['auc_both']:.4f}\")\n"
        "print(f\"Лучшая одиночная мода: {gain['best_single_name']} ({gain['best_single']:.4f})\")\n"
        "print(f\"Прирост от объединения:          {gain['gain_abs']:+.4f} ROC-AUC ({gain['gain_rel_pct']:+.2f}%)\")\n"
        "print()\n"
        "print(f\"Стабильность по seed: {stability['gain_abs'].min():+.4f} .. {stability['gain_abs'].max():+.4f}\")\n"
        "print(f\"Текстовый запрос -> класс: precision@5 = {retrieval['mean_precision_at_k']:.4f}\")\n"
        "print(f\"Векторный поиск: precision@5 = {search_report['precision_at_k_plain']:.4f}, \"\n"
        "      f\"recall@5 = {search_report['recall_at_k_vs_bruteforce']:.4f}, \"\n"
        "      f\"медиана latency = {search_report['latency_plain_ms_median']:.1f} мс\")\n"
        "print()\n"
        "print('КОГДА ДОСТАТОЧНО ТАБЛИЦЫ:')\n"
        "print('  если признаки сигнала (RMS, спектр) дают ROC-AUC не хуже объединённой модели —')\n"
        "print('  обучать энкодер и платить за инференс смысла нет.')\n"
        "print('КОГДА НУЖНО АУДИО:')\n"
        "print('  если прирост положительный и устойчивый по seed, а сценарий требует семантики')\n"
        "print('  (автомодерация, поиск по описанию), а не только громкости и спектра.')"
    ),
    md(
        "### Ограничения работы\n\n"
        "1. **Срез данных.** Полный UrbanSound8K — 8732 клипа; при `LAB7_N_MAX` используется\n"
        "   стратифицированный срез. Метрики на срезе менее устойчивы.\n"
        "2. **CPU-энкодинг.** CLAP на CPU даёт ~0.5 клипа/с, поэтому размер среза ограничен\n"
        "   временем, а не данными.\n"
        "3. **Качество разметки.** Метка `is_alert` — производная от класса звука, а не\n"
        "   независимая экспертная разметка.\n"
        "4. **Стоимость энкодинга.** Векторизация каталога — разовая операция; инференс нового\n"
        "   клипа стоит один проход энкодера (единицы мс на GPU).\n\n"
        "### Рекомендация\n\n"
        "Для сценария автомодерации аудиообъявлений: если прирост мультимодальности положителен\n"
        "и устойчив, использовать CLAP-эмбеддинги обязательно — они ловят семантику, недоступную\n"
        "спектральным статистикам. Если прирост в пределах шума — достаточно табличных признаков,\n"
        "и это сильно дешевле в эксплуатации."
    ),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = os.path.join(ROOT, "lab7.ipynb")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(notebook, fh, ensure_ascii=False, indent=1)
    print(f"Ноутбук записан: {out} ({len(CELLS)} ячеек)")


if __name__ == "__main__":
    main()
