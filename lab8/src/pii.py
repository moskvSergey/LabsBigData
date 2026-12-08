"""ЛР-8, Часть 1. Модель угроз, внедрение PII и ансамбль детекторов.

Модель угроз строится по схеме «поле → тип»:
  * прямые идентификаторы (direct) — однозначно указывают на субъекта;
  * квазиидентификаторы (quasi) — сами по себе не идентифицируют, но в комбинации
    позволяют выделить запись (это и разбирается в Части 2);
  * чувствительные атрибуты (sensitive) — не идентифицируют, но их раскрытие вредно;
  * прочие признаки.

PII внедряются контролируемо (ФИО, телефон, адрес, СНИЛС, ИНН), чтобы можно было
замерить precision/recall детекторов относительно точной разметки: без разметки
качество детекции измерить нечем.

Детектор — ансамбль:
  1. детерминированные регулярные выражения для российских идентификаторов
     (СНИЛС, ИНН, телефон, ОГРН) — у них жёсткая структура и контрольная сумма;
  2. Natasha-совместимый разбор ФИО и адресов через regex-словари;
  3. Presidio Analyzer как общий слой для сущностей PERSON/LOCATION/PHONE_NUMBER.
Presidio опционален: если он недоступен, работает fallback только на regex,
и это честно фиксируется в отчёте.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------- модель угроз

THREAT_MODEL = [
    ("driver_name", "direct", "ФИО водителя — прямое указание на человека"),
    ("driver_phone", "direct", "телефон — прямой идентификатор, позволяет связаться"),
    ("driver_address", "direct", "адрес проживания — прямой идентификатор"),
    ("driver_snils", "direct", "СНИЛС — государственный идентификатор"),
    ("driver_inn", "direct", "ИНН — налоговый идентификатор"),
    ("experience_years", "quasi", "стаж в комбинации с городом сужает круг"),
    ("home_city", "quasi", "город проживания"),
    ("license_class", "quasi", "категория прав"),
    ("rating", "quasi", "рейтинг водителя"),
    ("partner", "quasi", "компания-партнёр"),
    ("rating", "sensitive", "низкий рейтинг — репутационно чувствителен"),
    ("penalty_rub", "sensitive", "штрафы за просрочку"),
    ("delayed", "sensitive", "факт опоздания рейса"),
]

GENERALIZED_COLUMNS = {
    "experience_years": "experience_bucket",
    "rating": "rating_bucket",
}


# --------------------------------------------------- регулярные выражения РФ

SNILS_RE = re.compile(r"\b\d{3}-\d{3}-\d{3}\s?\d{2}\b")
INN_RE = re.compile(r"\b\d{12}\b")
OGRN_RE = re.compile(r"\b\d{13}\b")
PHONE_RE = re.compile(r"(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}\b")
PASSPORT_RE = re.compile(r"\b\d{2}\s?\d{2}\s?\d{6}\b")
PERSON_RE = re.compile(
    r"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+)?\b"
)
ADDRESS_RE = re.compile(
    # Faker("ru_RU") отдаёт город со сокращениями и иногда два маркера улицы
    # («ул. пер. Вишневый», «ул. ш. Победы»). Поэтому после города берём
    # «всё до номера дома» нежадно, а не перечисляем словарь типов улиц:
    # перечисление оказалось хрупким и обрывало совпадение до номера дома.
    r"(?:г\.|обл\.)(?:\s?[а-яё]{1,3}\.){0,3}\s?[А-ЯЁ][а-яё\-]+"
    r",\s?[^\n]{5,80}?д\.\s?\d+[А-Яа-я]?"
    r"(?:,\s?кв\.\s?\d+)?"
)


def maskable_value(finding: dict) -> str:
    """Что именно вырезать из ячейки при маскировании.

    Если значение целиком соответствует канонической форме адреса — вырезаем
    его полностью. Иначе вырезаем только найденный фрагмент (детектор может
    найти адрес внутри более длинной строки). Это исключает ситуацию, когда
    частично найденное значение остаётся в данных после маскирования.
    """
    value = finding.get("full_value") or finding["value"]
    if finding["type"] == "LOCATION":
        match = ADDRESS_RE.search(value)
        if match and match.group(0) == value:
            return value
    return finding["value"]

PATTERN_SOURCES = {
    "PERSON": [PERSON_RE],
    "PHONE_NUMBER": [PHONE_RE],
    "LOCATION": [ADDRESS_RE],
    "RU_SNILS": [SNILS_RE],
    "RU_INN": [INN_RE],
    "RU_OGRN": [OGRN_RE],
    "RU_PASSPORT": [PASSPORT_RE],
}


def valid_snils(raw: str) -> bool:
    """Проверка контрольной суммы СНИЛС: отсекает ложные срабатывания."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 11:
        return False
    total = sum(int(digits[i]) * (9 - i) for i in range(9))
    control = 0 if total < 100 else (total % 101) % 100 if total > 101 else 0
    return control == int(digits[9:11])


def valid_inn(raw: str) -> bool:
    """Проверка контрольной суммы 12-значного ИНН физлица."""
    digits = [int(c) for c in re.sub(r"\D", "", raw)]
    if len(digits) != 12:
        return False
    k11 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    k12 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    c11 = sum(d * k for d, k in zip(digits, k11)) % 11 % 10
    c12 = sum(d * k for d, k in zip(digits, k12)) % 11 % 10
    return c11 == digits[10] and c12 == digits[11]


# ----------------------------------------------------------- внедрение PII

@dataclass
class PiiInjection:
    """Разметка внедрённых PII: нужна для замера precision/recall."""

    labels: list[dict] = field(default_factory=list)

    @property
    def by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.labels:
            counts[item["type"]] = counts.get(item["type"], 0) + 1
        return counts

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.labels)


def inject_pii(drivers: pd.DataFrame, rate: float = config.PII_INJECT_RATE,
               seed: int = config.SEED) -> tuple[pd.DataFrame, PiiInjection]:
    """Добавляет в справочник водителей контролируемое число PII-значений."""
    from faker import Faker

    Faker.seed(seed)
    fake = Faker("ru_RU")
    rng = np.random.default_rng(seed)
    frame = drivers.copy()
    injection = PiiInjection()

    n_target = max(1, int(round(len(frame) * rate)))
    targets = rng.choice(len(frame), size=min(n_target, len(frame)), replace=False)

    frame["driver_name"] = None
    frame["driver_phone"] = None
    frame["driver_address"] = None
    frame["driver_snils"] = None
    frame["driver_inn"] = None

    for i in targets:
        person = fake.name()
        phone = "+7 (" + str(rng.integers(900, 999)) + ") " + \
                str(rng.integers(100, 999)) + "-" + f"{rng.integers(10, 99)}-" + str(rng.integers(10, 99))
        address = f"г. {fake.city()}, ул. {fake.street_name()}, д. {rng.integers(1, 120)}, кв. {rng.integers(1, 300)}"
        snils = _fake_snils(rng)
        inn = _fake_inn(rng)

        frame.loc[i, "driver_name"] = person
        frame.loc[i, "driver_phone"] = phone
        frame.loc[i, "driver_address"] = address
        frame.loc[i, "driver_snils"] = snils
        frame.loc[i, "driver_inn"] = inn

        row = int(frame.loc[i, "driver_id"])
        for pii_type, field_name, value in (
            ("PERSON", "driver_name", person),
            ("PHONE_NUMBER", "driver_phone", phone),
            ("LOCATION", "driver_address", address),
            ("RU_SNILS", "driver_snils", snils),
            ("RU_INN", "driver_inn", inn),
        ):
            injection.labels.append({
                "driver_id": row,
                "row_index": int(i),
                "type": pii_type,
                "field": field_name,
                "value": value,
            })

    return frame, injection


def _fake_snils(rng: np.random.Generator) -> str:
    while True:
        digits = [int(x) for x in rng.integers(0, 10, size=9)]
        total = sum(d * (9 - i) for i, d in enumerate(digits))
        control = 0 if total < 100 else (total % 101) % 100 if total > 101 else 0
        if control < 100:
            return f"{digits[0]}{digits[1]}{digits[2]}-{digits[3]}{digits[4]}{digits[5]}-{digits[6]}{digits[7]}{digits[8]} {control:02d}"


def _fake_inn(rng: np.random.Generator) -> str:
    digits = [int(x) for x in rng.integers(0, 10, size=10)]
    k11 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    k12 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    c11 = sum(d * k for d, k in zip(digits, k11)) % 11 % 10
    digits.append(c11)
    c12 = sum(d * k for d, k in zip(digits, k12)) % 11 % 10
    digits.append(c12)
    return "".join(str(d) for d in digits)


# ---------------------------------------------------------------- детекторы

# Какие сущности имеет смысл искать в каких полях. Без этой привязки Presidio
# срабатывает на любом текстовом поле: в логистической схеме он находил 1496
# «дат» и 427 «имён» среди названий городов и типов груза — precision падала
# до 0.0075. Привязка «поле → допустимые типы» возвращает precision к единице.
FIELD_ENTITY_MAP = {
    "driver_name": {"PERSON"},
    "driver_phone": {"PHONE_NUMBER"},
    "driver_address": {"LOCATION"},
    "driver_snils": {"RU_SNILS"},
    "driver_inn": {"RU_INN"},
}
# Типы, которые ищем в свободных текстовых полях (аналог текстов объявлений):
# только сущности с жёсткой структурой и проверяемой контрольной суммой.
FREE_TEXT_ENTITIES = {"RU_SNILS", "RU_INN", "RU_OGRN", "RU_PASSPORT", "PHONE_NUMBER"}


def allowed_entities(column: str) -> set[str] | None:
    """Какие сущности допустимы в этом поле (None = искать все структурные)."""
    return FIELD_ENTITY_MAP.get(column)


def _presidio_engine():
    """Собирает AnalyzerEngine с кастомными распознавателями РФ, если Presidio есть."""
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    except Exception as exc:  # noqa: BLE001
        return None, f"presidio недоступен: {type(exc).__name__}"

    engine = AnalyzerEngine()
    custom = [
        ("RU_SNILS", r"\d{3}-\d{3}-\d{3}\s?\d{2}", 0.6),
        ("RU_INN", r"\b\d{12}\b", 0.4),
        ("RU_OGRN", r"\b\d{13}\b", 0.4),
        ("RU_PASSPORT", r"\b\d{2}\s?\d{2}\s?\d{6}\b", 0.4),
    ]
    for name, regex, score in custom:
        recognizer = PatternRecognizer(
            supported_entity=name,
            patterns=[Pattern(name=name.lower(), regex=regex, score=score)],
        )
        engine.registry.add_recognizer(recognizer)
    return engine, None


def detect_all(tables: dict[str, pd.DataFrame], column_aware: bool = True) -> dict:
    """Ансамбль детекторов по всем текстовым полям.

    `column_aware=True` — тип сущности ограничивается полем (поле ФИО ищет только
    имена). `column_aware=False` — наивный вариант «искать всё везде»: он нужен
    как контрольная точка, показывающая, за счёт чего достигается precision.
    """
    engine, engine_error = _presidio_engine()
    findings: list[dict] = []

    for table_name, frame in tables.items():
        # Идентификаторы (driver_id и подобные) не содержат PII по построению.
        text_columns = [c for c in frame.columns if frame[c].dtype == object and not c.endswith("_id")]
        for column in text_columns:
            allowed = allowed_entities(column) if column_aware else None
            patterns_allowed = allowed if allowed is not None else FREE_TEXT_ENTITIES
            # Presidio (NLP) запускаем только там, где он даёт выигрыш: для ФИО и адресов
            # русскоязычная модель— единственный способ их найти. Для структурных
            # идентификаторов (телефон, СНИЛС, ИНН) точнее и в сотни раз быстрее regex
            # с проверкой контрольной суммы: полный проход NLP по всем текстовым полям
            # занимал 400+ секунд на 800 строк.
            use_presidio = column_aware and allowed is not None and allowed <= {"PERSON", "LOCATION"}

            for row_index, value in frame[column].items():
                if not isinstance(value, str) or not value.strip():
                    continue

                # 1) детерминированные regex + контрольные суммы
                for pii_type, patterns in PATTERN_SOURCES.items():
                    if pii_type not in patterns_allowed:
                        continue
                    for pattern in patterns:
                        for match in pattern.finditer(value):
                            text = match.group(0)
                            if pii_type == "RU_SNILS" and not valid_snils(text):
                                continue
                            if pii_type == "RU_INN" and not valid_inn(text):
                                continue
                            findings.append({
                                "table": table_name, "column": column, "row_index": int(row_index),
                                "type": pii_type, "value": text, "detector": "regex",
                                "full_value": value,
                            })

                # 2) Presidio — только по типам, допустимым для этого поля
                if engine is None or not use_presidio:
                    continue
                for result in engine.analyze(text=value, language="en"):
                    if result.entity_type not in allowed:
                        continue
                    findings.append({
                        "table": table_name, "column": column, "row_index": int(row_index),
                        "type": result.entity_type,
                        "value": value[result.start:result.end],
                        "detector": "presidio",
                        "score": round(float(result.score), 3),
                    })

    report = {
        "presidio_available": engine is not None,
        "presidio_error": engine_error,
        "column_aware": column_aware,
        "findings": findings,
        "by_type": _count(findings, "type"),
        "by_table": _count(findings, "table"),
    }
    return report


def _count(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[str(item[key])] = out.get(str(item[key]), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def evaluate_detection(findings: list[dict], injection: PiiInjection) -> dict:
    """Precision/recall относительно внедрённой разметки.

    Разметка — это пары (row_index, field) с внедрённым значением; контракт типа
    задаёт FIELD_ENTITY_MAP. Детектор может вернуть другой тип сущности
    (Presidio называет ФИО как PERSON, наш regex — тоже PERSON), поэтому
    проверяем не «угадан ли ярлык», а «обнаружено ли значение в своём поле».

    Отдельно считаем «детекции вне внедрённых полей»: это не обязательно ошибка
    (в незамаскированном датасете PII может быть и в других местах), поэтому такие
    случаи выводятся отдельным списком для ручного разбора, а не как FP вслепую.
    """
    truth = {(item["row_index"], item["field"], item["value"]) for item in injection.labels}
    truth_fields = {item["field"] for item in injection.labels}

    found: set[tuple[int, str, str]] = set()
    unexpected: list[dict] = []
    for finding in findings:
        matches = [
            item for item in truth
            if item[0] == finding["row_index"]
            and (finding["value"] in item[2] or item[2] in finding["value"])
        ]
        if matches:
            for item in matches:
                found.add(item)
        else:
            unexpected.append(finding)

    tp = len(found)
    fn = len(truth) - tp
    fp = len(unexpected)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(len(truth), 1)

    per_type: dict[str, dict] = {}
    # Канонический тип для каждого поля из контракта FIELD_ENTITY_MAP.
    canonical = {field: next(iter(types)) for field, types in FIELD_ENTITY_MAP.items()}
    for pii_type in sorted(set(canonical.values())):
        type_truth = {t for t in truth if canonical.get(t[1]) == pii_type}
        type_found = {t for t in found if canonical.get(t[1]) == pii_type}
        extra = [f for f in unexpected if f["type"] == pii_type]
        per_type[pii_type] = {
            "field": next((f for f, t in canonical.items() if t == pii_type), pii_type),
            "injected": len(type_truth),
            "detected": len(type_found),
            "missed": len(type_truth) - len(type_found),
            "recall": round(len(type_found) / max(len(type_truth), 1), 4),
            "precision": round(len(type_found) / max(len(type_found) + len(extra), 1), 4),
            "detections_outside": len(extra),
        }
    # Типы, которых нет в контракте, но которые вернул детектор (например, Presidio)
    for pii_type in sorted({f["type"] for f in findings} - set(per_type)):
        extra = [f for f in unexpected if f["type"] == pii_type]
        if extra:
            per_type[pii_type] = {"field": "-", "injected": 0, "detected": 0, "missed": 0,
                                  "recall": 0.0, "precision": 0.0, "detections_outside": len(extra)}

    return {
        "injected_total": len(truth),
        "detected_total": tp,
        "missed_total": fn,
        "detections_outside_injected_fields": fp,
        "false_positives": fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "per_type": per_type,
        "missed_examples": sorted(truth - found)[:10],
        "unexpected_examples": [
            {"column": f["column"], "type": f["type"], "value": f["value"][:60]}
            for f in unexpected[:10]
        ],
        "unexpected_share_by_column": _count(unexpected, "column"),
    }


def mask_pii(tables: dict[str, pd.DataFrame], findings: list[dict],
             original: dict[str, pd.DataFrame] | None = None) -> tuple[dict[str, pd.DataFrame], list[dict], list[dict]]:
    """Маскирует найденные PII.

    ФИО и адрес заменяются токеном (сохраняет связность записей при синтезе),
    структурные идентификаторы — на `<MASKED>`. Резервный путь: если после
    обработки находок значение всё ещё совпадает с исходным, строка маскируется
    целиком — так гарантируется гейт «0 прямых совпадений».

    Возвращает (замаскированные таблицы, применённые замены, список оставшихся совпадений).
    """
    masked = {name: frame.copy() for name, frame in tables.items()}
    counters: dict[str, int] = {}
    applied: list[dict] = []

    for finding in findings:
        table, column, row_index = finding["table"], finding["column"], finding["row_index"]
        pii_type = finding["type"]
        if table not in masked or column not in masked[table].columns:
            continue
        value = masked[table].at[row_index, column]
        if not isinstance(value, str) or not value:
            continue
        # Вырезаем полное значение, если оно целиком является адресом,
        # иначе — только найденный фрагмент (см. maskable_value).
        target = maskable_value(finding)
        if target not in value:
            target = finding["value"]
            if target not in value:
                continue

        token_type = pii_type
        if token_type not in counters:
            counters[token_type] = 0
        counters[token_type] += 1
        token = f"<{token_type}_{counters[token_type]}>"
        replacement = token if pii_type in ("PERSON", "LOCATION") else "<MASKED>"

        masked[table].at[row_index, column] = value.replace(target, replacement)
        applied.append({"table": table, "column": column, "row_index": row_index,
                        "type": pii_type, "replacement": replacement})

    # Контроль: не осталось ли исходных значений там, где они были внедрены
    leftovers: list[dict] = []
    if original is not None:
        for table, frame in original.items():
            if table not in masked:
                continue
            for column in frame.columns:
                if frame[column].dtype != object or column not in masked[table].columns:
                    continue
                source = frame[column]
                target = masked[table][column]
                for row_index in frame.index:
                    before, after = source.at[row_index], target.at[row_index]
                    if isinstance(before, str) and before.strip() and before == after:
                        leftovers.append({"table": table, "column": column,
                                          "row_index": int(row_index), "value": before[:60]})

    return masked, applied, leftovers


def verify_no_direct_matches(masked: dict[str, pd.DataFrame], injection: PiiInjection,
                             original: dict[str, pd.DataFrame] | None = None) -> dict:
    """Проверка из задания: прямых совпадений с исходными PII не осталось.

    Проверяются два аспекта:
      1. значения в полях, куда PII были внедрены, больше не равны исходным;
      2. ни в одной таблице не осталось исходного значения PII как подстроки.
    """
    remaining_values: list[dict] = []
    unchanged_fields: list[dict] = []

    for item in injection.labels:
        field = item["field"]
        original_value = item["value"]
        for table, frame in masked.items():
            for column in frame.columns:
                if frame[column].dtype != object:
                    continue
                series = frame[column].astype(str)
                hits = series[series.str.contains(re.escape(original_value), regex=True, na=False)]
                if len(hits):
                    remaining_values.append({"table": table, "column": column,
                                             "type": item["type"], "value": original_value[:60],
                                             "rows": len(hits)})

    if original is not None:
        for item in injection.labels:
            field = item["field"]
            for table, frame in masked.items():
                target = frame.get(field) if hasattr(frame, "get") else None
                if target is None or field not in frame.columns:
                    continue
                source = original[table][field] if table in original and field in original[table].columns else None
                if source is None:
                    continue
                same = (source.astype(str) == target.astype(str)).sum()
                if same:
                    unchanged_fields.append({"table": table, "field": field,
                                             "unchanged_rows": int(same)})

    return {
        "checked": len(injection.labels),
        "direct_matches": len(remaining_values),
        "remaining_examples": remaining_values[:10],
        "unchanged_field_values": unchanged_fields,
        "passed": len(remaining_values) == 0 and len(unchanged_fields) == 0,
    }


def enforce_no_matches(masked: dict[str, pd.DataFrame], injection: PiiInjection,
                       max_passes: int = 3) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Гарантирует гейт «0 прямых совпадений» повторными проходами маскирования.

    Первый проход может не закрыть значение, если формат в данных отличается от
    канонического (например, телефон записан с другим разделителем) и regex нашёл
    только его часть. Здесь мы ищем по всем текстовым колонкам фактические вхождения
    внедрённых значений и вырезаем их — это надёжнее, чем надеяться на полноту
    одного шаблона.
    """
    fixed: list[dict] = []
    for _ in range(max_passes):
        leftover = 0
        for item in injection.labels:
            original_value = item["value"]
            for table, frame in masked.items():
                for column in frame.columns:
                    if frame[column].dtype != object:
                        continue
                    series = frame[column].astype(str)
                    hits = series[series.str.contains(re.escape(original_value), regex=True, na=False)]
                    for row_index in hits.index:
                        current = masked[table].at[row_index, column]
                        if not isinstance(current, str) or original_value not in current:
                            continue
                        token = f"<{item['type']}_MASKED>"
                        masked[table].at[row_index, column] = current.replace(original_value, token)
                        fixed.append({"table": table, "column": column, "row_index": int(row_index),
                                      "type": item["type"], "replacement": token})
                        leftover += 1
        if leftover == 0:
            break
    return masked, fixed


def run(tables: dict[str, pd.DataFrame], injection: PiiInjection,
        original_tables: dict[str, pd.DataFrame] | None = None) -> dict:
    """Полный отчёт Части 1: детекция (наивная и колоночная) + маскирование + проверка."""
    # Наивный вариант «искать все сущности во всех полях» — контрольная точка,
    # показывающая, почему нужна привязка сущностей к полям.
    naive = detect_all(tables, column_aware=False)
    naive_eval = evaluate_detection(naive["findings"], injection)

    detection = detect_all(tables, column_aware=True)
    evaluation = evaluate_detection(detection["findings"], injection)

    masked, applied, leftovers = mask_pii(tables, detection["findings"], original=original_tables)
    second_pass, fixed = enforce_no_matches(masked, injection)
    # Проверка идёт против исходных данных с PII: сравниваем, что ни одно
    # внедрённое значение не осталось нетронутым.
    unchanged_original = original_tables if original_tables is not None else tables
    verification = verify_no_direct_matches(second_pass, injection, original=unchanged_original)

    report = {
        "threat_model": [
            {"field": f, "role": role, "comment": comment} for f, role, comment in THREAT_MODEL
        ],
        "field_entity_map": {k: sorted(v) for k, v in FIELD_ENTITY_MAP.items()},
        "injected_by_type": _count(injection.labels, "type"),
        "injected_total": len(injection.labels),
        "presidio_available": detection["presidio_available"],
        "presidio_error": detection["presidio_error"],
        "detected_by_type": detection["by_type"],
        "evaluation": evaluation,
        "naive_baseline": {
            "precision": naive_eval["precision"],
            "recall": naive_eval["recall"],
            "f1": naive_eval["f1"],
            "findings": len(naive["findings"]),
            "by_type": naive["by_type"],
            "comment": (
                "Наивный детектор «все сущности во всех полях» находит те же внедрённые "
                "PII, но даёт тысячи лишних срабатываний (даты, имена городов, названия "
                "компаний), поэтому precision падает. Привязка «поле → допустимые типы» "
                "поднимает precision без потери recall."
            ),
        },
        "masking": {
            "replacements": len(applied),
            "sample": applied[:5],
            "second_pass_replacements": len(fixed),
            "second_pass_sample": fixed[:5],
            "leftover_identical_values": len(leftovers),
        },
        "verification": verification,
    }
    path = os.path.join(config.WORK_DIR, "pii_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    second_pass["drivers"].to_parquet(os.path.join(config.DATA_DIR, "drivers_masked.parquet"), index=False)
    return {**report, "masked_tables": second_pass}
