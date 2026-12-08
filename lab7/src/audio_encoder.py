"""ЛР-7, Часть 2. Аудио-текстовые эмбеддинги CLAP в батчах.

Вариант 8 — аудиодатасет, поэтому используется CLAP (Contrastive Language-Audio
Pretraining) вместо визуального CLIP: функциональность та же (вектор + сопоставление
с текстом), но модель умеет работать с аудио. Модель заморожена, обучается только
probe-классификатор в Части 4.

Векторы L2-нормируются: тогда косинус равен скалярному произведению, и косинусный
поиск в LanceDB (Часть 5) работает без дополнительных преобразований.
"""

from __future__ import annotations

import os
import time

import numpy as np

from . import config


def _torch():
    import torch

    return torch


def default_device() -> str:
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def load_encoder():
    """Загружает замороженный энкодер CLAP и его процессор признаков."""
    from transformers import ClapModel, ClapProcessor

    started = time.perf_counter()
    model = ClapModel.from_pretrained(config.CLAP_MODEL_NAME)
    processor = ClapProcessor.from_pretrained(config.CLAP_MODEL_NAME)
    model.eval()

    torch = _torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    for param in model.parameters():          # замороженный энкодер: градиенты не нужны
        param.requires_grad_(False)

    print(f"энкодер {config.CLAP_MODEL_NAME} на {device} за {time.perf_counter() - started:.1f} с")
    return model, processor, device


def embed_audio(audio: np.ndarray, model=None, processor=None, device: str | None = None,
                batch_size: int | None = None, verbose: bool = True) -> np.ndarray:
    """Считает CLAP-эмбеддинги для матрицы аудио [N, samples].

    Возвращает float32 [N, EMBEDDING_DIM], L2-нормированные по строкам.
    """
    torch = _torch()
    if model is None or processor is None:
        model, processor, device = load_encoder()
    device = device or default_device()
    batch_size = batch_size or config.EMBED_BATCH_SIZE

    cache = os.path.join(config.CACHE_DIR, f"clap_{len(audio)}_{config.CLAP_MODEL_NAME.replace('/', '_')}.npy")
    if os.path.exists(cache):
        vectors = np.load(cache)
        if vectors.shape[0] == len(audio):
            if verbose:
                print(f"  эмбеддинги взяты из кэша: {vectors.shape}")
            return vectors
        if verbose:
            print(f"  кэш эмбеддингов не подходит по размеру ({vectors.shape}), пересчитываю")

    started = time.perf_counter()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(audio), batch_size):
            batch = [np.asarray(x, dtype=np.float32) for x in audio[start:start + batch_size]]
            # transformers 5.x принимает параметр `audio` (не `audios`).
            inputs = processor(
                audio=batch,
                sampling_rate=config.AUDIO_SAMPLING_RATE,
                return_tensors="pt",
                padding=True,
            )
            feats = _as_tensor(model.get_audio_features(**{k: v.to(device) for k, v in inputs.items()}))
            # L2-нормировка: косинус становится скалярным произведением.
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.cpu().numpy().astype(np.float32))
            if verbose and (start // batch_size) % 25 == 0 and start:
                print(f"  энкодинг: {start}/{len(audio)}", flush=True)

    vectors = np.concatenate(chunks, axis=0)
    np.save(cache, vectors)
    if verbose:
        elapsed = time.perf_counter() - started
        print(f"  энкодинг {len(audio)} клипов: {elapsed:.1f} с ({len(audio) / max(elapsed, 1e-9):.1f} клип/с)")
        print(f"  кэш: {cache} ({os.path.getsize(cache) / 1e6:.1f} МБ)")
    return vectors


def _as_tensor(output):
    """Достаёт тензор признаков из ответа модели.

    transformers 5.x возвращает BaseModelOutputWithPooling, более старые версии —
    сам тензор. Поддерживаем оба варианта, чтобы код не зависел от версии.
    """
    for attribute in ("pooler_output", "last_hidden_state", "text_embeds", "audio_embeds"):
        candidate = getattr(output, attribute, None)
        if candidate is not None:
            tensor = candidate
            # last_hidden_state имеет форму [B, T, D] — усредняем по времени
            if tensor.dim() == 3:
                tensor = tensor.mean(dim=1)
            return tensor
    return output


def check_normalized(vectors: np.ndarray, atol: float = 1e-3) -> tuple[bool, float]:
    """Проверка из задания: нормы эмбеддингов близки к 1."""
    norms = np.linalg.norm(vectors, axis=1)
    return bool(np.allclose(norms, np.ones_like(norms), atol=atol)), float(norms.mean())


def embed_text(texts: list[str], model=None, processor=None, device: str | None = None) -> np.ndarray:
    """Эмбеддинги текстовых описаний — для проверки «запрос -> объекты класса»."""
    torch = _torch()
    if model is None or processor is None:
        model, processor, device = load_encoder()
    device = device or default_device()
    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        feats = _as_tensor(model.get_text_features(**{k: v.to(device) for k, v in inputs.items()}))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)


def text_queries() -> dict[str, str]:
    """Текстовые описания для проверки сопоставления аудио и текста (Часть 2, п.4)."""
    return {
        "air_conditioner": "the sound of an air conditioner humming",
        "car_horn": "a car horn honking in traffic",
        "children_playing": "children playing and shouting outside",
        "dog_bark": "a dog barking",
        "drilling": "an electric drill boring into a wall",
        "engine_idling": "a car engine idling",
        "gun_shot": "a gunshot",
        "jackhammer": "a jackhammer breaking pavement",
        "siren": "an ambulance siren wailing",
        "street_music": "street musicians playing music",
    }
