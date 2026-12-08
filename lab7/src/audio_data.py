"""ЛР-7, Часть 1. Загрузка аудиодатасета, препроцессинг и кэширование.

Вариант 8: MahiA/UrbanSound8K (зеркало UrbanSound8K, аудио + табличная часть).

Датасет отдаёт только `classname` и `path`, поэтому метаданные (класс, fold)
восстанавливаются из пути: `audios/fold4/16692-5-0-8.wav`, где первый индекс —
исходный clip_id UrbanSound8K. Именно clip_id используется как группа при
разделении на train/test, чтобы не допустить утечки (см. Часть 3).

Аудио читается напрямую из parquet (файлы лежат в репозитории датасета),
приводится к единой длине/частоте и вместе с табличными признаками
кладётся в один parquet-кэш — повторный препроцессинг не выполняется.
"""

from __future__ import annotations

import io
import json
import os
import re
import time

import numpy as np
import pandas as pd

from . import config

DATASET_NAME = "MahiA/UrbanSound8K"
_PATH_RE = re.compile(r"fold(?P<fold>\d+)[/\\](?P<clip>\d+)-(?P<class_id>\d+)-(?P<occurrence>\d+)-(?P<slice>\d+)\.wav")


def _features_from_path(path: str) -> dict:
    """Восстанавливаем табличные метаданные из имени файла UrbanSound8K."""
    match = _PATH_RE.search(path)
    if not match:
        return {"fold": -1, "clip_id": -1, "class_id": -1, "classname": "", "slice_id": -1}
    class_id = int(match.group("class_id"))
    classname, is_alert = config.URBANSOUND_CLASSES.get(class_id, ("unknown", False))
    return {
        "fold": int(match.group("fold")),
        "clip_id": int(match.group("clip")),
        "class_id": class_id,
        "classname": classname,
        "slice_id": int(match.group("slice")),
        "is_alert": is_alert,
    }


def _signal_features(y: np.ndarray, sr: int) -> dict:
    """Простые табличные признаки сигнала (без эмбеддингов).

    Это «табличная модальность» варианта: то, что можно посчитать без
    обученной модели. Спектральные статистики хорошо разделяют
    тональные сигналы (сирена, сигнал) и широкополосный шум (дрель).
    """
    feats: dict = {}
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return dict.fromkeys(
            ["duration_sec", "rms_mean", "rms_std", "zcr_mean", "centroid_mean",
             "bandwidth_mean", "rolloff_mean"], 0.0
        )
    feats["duration_sec"] = float(y.size) / sr
    rms = np.sqrt(np.mean(y ** 2))
    feats["rms_mean"] = float(rms)
    feats["rms_std"] = float(np.std(np.abs(y)))
    feats["zcr_mean"] = float(np.mean(np.abs(np.diff(np.sign(y))) > 0))
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(y.size, 1.0 / sr)
    power = spec ** 2
    total = float(power.sum()) or 1.0
    centroid = float((freqs * power).sum() / total)
    feats["centroid_mean"] = centroid
    feats["bandwidth_mean"] = float(np.sqrt(((freqs - centroid) ** 2 * power).sum() / total))
    cumulative = np.cumsum(power)
    rolloff_idx = int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))
    feats["rolloff_mean"] = float(freqs[min(rolloff_idx, freqs.size - 1)])
    return feats


def _audio_path(path: str) -> str:
    """Локальный путь для одного wav (плоское имя: fold и base уже в пути)."""
    return os.path.join(config.CLIP_DIR, path.replace("/", "__"))


def fetch_clip(path: str, verbose: bool = False) -> str | None:
    """Скачивает один wav из репозитория датасета и кэширует его на диске.

    Датасет-зеркало отдаёт только метаданные (`path`), сами wav лежат в том же
    репозитории и тянутся по одному. Файлы кэшируются, поэтому повторный запуск
    ноутбука не качает их заново. Аудио в git не коммитится.
    """
    local = _audio_path(path)
    if os.path.exists(local):
        return local
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(DATASET_NAME, path, repo_type="dataset")
        os.replace(downloaded, local)
        if verbose:
            print(f"    скачан {path} ({os.path.getsize(local) / 1e6:.2f} МБ)")
        return local
    except Exception as exc:  # нет сети или файла — клип просто выпадет из среза
        if verbose:
            print(f"    не удалось получить {path}: {type(exc).__name__}")
        return None


def _read_audio_file(local_path: str, target_sr: int, target_len: int) -> np.ndarray:
    """Декодирует локальный wav и приводит его к фиксированной длине."""
    import soundfile as sf

    if not local_path or not os.path.exists(local_path):
        return np.zeros(target_len, dtype=np.float32)
    data, sr = sf.read(local_path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        ratio = target_sr / float(sr)
        new_len = int(round(data.size * ratio))
        data = np.interp(np.linspace(0, data.size - 1, new_len), np.arange(data.size), data).astype(np.float32)
    if data.size >= target_len:
        data = data[:target_len]
    else:
        data = np.pad(data, (0, target_len - data.size))
    return np.asarray(data, dtype=np.float32)


def build_metadata(n_max: int | None = None, verbose: bool = True) -> pd.DataFrame:
    """Собирает метаданные по всем клипам датасета (только пути, без аудио).

    Метаданные маленькие, поэтому кэшируются отдельно: это позволяет
    пересобрать признаки сигнала, не обходя датасет заново.
    """
    n_max = config.N_MAX if n_max is None else n_max
    cache = os.path.join(config.CACHE_DIR, "metadata.parquet")
    if os.path.exists(cache):
        frame = pd.read_parquet(cache)
        if n_max and len(frame) > n_max:
            return _stratified_slice(frame, n_max)
        return frame

    from datasets import load_dataset

    started = time.perf_counter()
    rows: list[dict] = []
    # Порядок в датасете сгруппирован по классам, поэтому обход не прерываем по
    # числу строк: иначе в срез попадёт один-два класса. Идём либо до конца
    # датасета, либо до набора MIN_PER_CLASS по каждому классу при активном N_MAX.
    limit = (n_max * 4) if n_max else None
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    for row in ds:
        info = _features_from_path(row["path"])
        info["path"] = row["path"]
        info["classname"] = info.get("classname") or row.get("classname", "")
        rows.append(info)
        if verbose and len(rows) % 2000 == 0:
            print(f"  метаданные: {len(rows)} клипов...", flush=True)
        if limit and len(rows) >= limit:
            break

    frame = pd.DataFrame(rows)
    frame = frame[frame["class_id"] >= 0].reset_index(drop=True)
    frame.to_parquet(cache, index=False)
    if verbose:
        print(f"  метаданные готовы: {len(frame)} клипов за {time.perf_counter() - started:.1f} с")
    if n_max:
        return _stratified_slice(frame, n_max)
    return frame


def _stratified_slice(frame: pd.DataFrame, n_max: int) -> pd.DataFrame:
    """Срез с сохранением пропорций классов и всех fold'ов."""
    if len(frame) <= n_max:
        return frame.reset_index(drop=True)
    parts = []
    per_class = max(config.MIN_PER_CLASS, n_max // max(frame["class_id"].nunique(), 1))
    for _, group in frame.groupby("class_id"):
        parts.append(group.head(per_class))
    sliced = pd.concat(parts, ignore_index=True)
    if len(sliced) > n_max:
        sliced = sliced.sample(n=n_max, random_state=config.SEED).reset_index(drop=True)
    return sliced


def preprocess(frame: pd.DataFrame | None = None, verbose: bool = True) -> pd.DataFrame:
    """Считает табличные признаки сигнала и кэширует результат.

    Результат — таблица `item_id + табличные признаки + путь к аудио`.
    Аудио в кэш не кладём (это десятки МБ), но кэш признаков избавляет от
    повторного декодирования при каждом запуске ноутбука.
    """
    frame = frame if frame is not None else build_metadata()
    cache = os.path.join(config.CACHE_DIR, "preprocessed.parquet")
    if os.path.exists(cache):
        cached = pd.read_parquet(cache)
        if len(cached) == len(frame):
            if verbose:
                print(f"  признаки сигнала взяты из кэша: {cache}")
            return cached

    target_len = int(config.AUDIO_DURATION_SEC * config.AUDIO_SAMPLING_RATE)

    started = time.perf_counter()
    locals_map = {path: fetch_clip(path) for path in frame["path"]}
    missing = sum(1 for v in locals_map.values() if v is None)
    download_sec = time.perf_counter() - started
    if verbose:
        print(f"  клипов скачано/взято из кэша: {len(locals_map) - missing} "
              f"(не получено {missing}) за {download_sec:.1f} с")

    rows: list[dict] = []
    started = time.perf_counter()
    for i, record in enumerate(frame.to_dict("records"), 1):
        audio = _read_audio_file(locals_map.get(record["path"]), config.AUDIO_SAMPLING_RATE, target_len)
        feats = _signal_features(audio, config.AUDIO_SAMPLING_RATE)
        rows.append({**record, **feats})
        if verbose and i % 500 == 0:
            print(f"  препроцессинг: {i}/{len(frame)}", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "item_id", np.arange(len(table)))
    table.to_parquet(cache, index=False)
    if verbose:
        print(f"  декодирование: {download_sec:.1f} с, признаки: {time.perf_counter() - started:.1f} с")
        print(f"  кэш: {cache} ({os.path.getsize(cache) / 1e6:.1f} МБ)")
    return table


def load_audio_matrix(table: pd.DataFrame, verbose: bool = True) -> np.ndarray:
    """Возвращает матрицу аудио [N, samples] в порядке строк таблицы.

    Матрица кэшируется в .npy: энкодинг CLAP и проверки качества
    используют один и тот же массив, декодирование делается один раз.
    """
    cache = os.path.join(config.CACHE_DIR, "audio.npy")
    if os.path.exists(cache):
        audio = np.load(cache)
        if audio.shape[0] == len(table):
            if verbose:
                print(f"  аудио взято из кэша: {audio.shape}")
            return audio

    target_len = int(config.AUDIO_DURATION_SEC * config.AUDIO_SAMPLING_RATE)
    matrix = np.zeros((len(table), target_len), dtype=np.float32)
    for i, path in enumerate(table["path"]):
        matrix[i] = _read_audio_file(fetch_clip(path), config.AUDIO_SAMPLING_RATE, target_len)
        if verbose and (i + 1) % 500 == 0:
            print(f"  декодирование: {i + 1}/{len(table)}", flush=True)
    np.save(cache, matrix)
    if verbose:
        print(f"  аудио закэшировано: {matrix.shape} ({os.path.getsize(cache) / 1e6:.1f} МБ)")
    return matrix


def write_manifest(table: pd.DataFrame, extra: dict | None = None) -> str:
    """Фиксирует состав среза: сколько строк, классов, fold'ов."""
    manifest = {
        "dataset": DATASET_NAME,
        "rows": int(len(table)),
        "classes": int(table["class_id"].nunique()),
        "folds": sorted(int(f) for f in table["fold"].unique()),
        "clip_ids": int(table["clip_id"].nunique()),
        "target_rate": float(table[config.TARGET_COLUMN].mean()) if config.TARGET_COLUMN in table else None,
        "seed": config.SEED,
        "tabular_columns": config.TABULAR_COLUMNS,
    }
    manifest.update(extra or {})
    with open(config.MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return config.MANIFEST_PATH
