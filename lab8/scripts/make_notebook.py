"""Генератор ноутбука отчёта ЛР-8 (lab8.ipynb).
Запуск:  python scripts/make_notebook.py
Структура повторяет шесть частей задания; каждая ячейка печатает числа,
которые затем попадают в работу work/*.json и в README.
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
        "# Лабораторная работа 8. BI — синтетика — модель\n\n"
        "**Вариант:** последняя цифра зачётки — **8**\n"
        "**Домен:** логистика (рейсы / груз / опоздания)\n"
        "**Целевая задача:** предсказать задержку рейса (`shipments.delayed`)\n"
        "**Бизнес-сценарий:** публикация датасета для сообщества (приоритет — приватность)\n\n"
        "**Рамка работы:** реальные персональные данные не используются. Все значения,\n"
        "включая PII, генерируются `Faker(\"ru_RU\")` с `seed=42` по схеме BI-системы.\n"
        "PII внедряются контролируемо — иначе нечем замерить precision/recall детекторов.\n\n"
        "**Порядок частей:** PII → k-anonymity → синтез → DP → оценка → публикация."
    ),
    code(
        "import os, sys, json, warnings\n"
        "from pathlib import Path\n"
        "\n"
        "ROOT = Path.cwd()\n"
        "if ROOT.name != 'lab8':\n"
        "    for cand in (ROOT / 'lab8', ROOT.parent / 'lab8'):\n"
        "        if cand.is_dir():\n"
        "            ROOT = cand; break\n"
        "os.chdir(ROOT); sys.path.insert(0, str(ROOT))\n"
        "warnings.filterwarnings('ignore')\n"
        "\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')          # ноутбук может выполняться без дисплея\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np, pandas as pd\n"
        "from src import config, mock_data, pii, anonymity, synthesis, privacy, evaluate, fl_sim\n"
        "pd.set_option('display.width', 160); pd.set_option('display.max_columns', 40)\n"
        "print('каталог:', ROOT)\n"
        "print('вариант:', config.VARIANT, '| домен:', config.DOMAIN)\n"
        "print('seed:', config.SEED, '| рейсов:', config.N_SHIPMENTS)"
    ),
    md(
        "## 0. Окружение и план работы\n\n"
        "Ноутбук вызывает модули `src/` по частям: каждый модуль печатает свои числа\n"
        "и сохраняет отчёт в `work/*.json`. Эти же отчёты читают автоматические проверки\n"
        "(`tests/check_requirements.py`), поэтому числа в ноутбуке и в README совпадают.\n\n"
        "Порядок: PII → k-anonymity → синтез → DP → оценка → публикация."
    ),
    md(
        "## Часть 1. Модель угроз и обнаружение PII\n\n"
        "Схема: пять таблиц (рейсы как таблица фактов + справочники).\n"
        "Модель угроз — таблица «поле → тип»: прямые идентификаторы, квазиидентификаторы,\n"
        "чувствительные атрибуты. Затем PII внедряются, детектируются и маскируются."
    ),
    code(
        "tables = mock_data.build()\n"
        "print('Таблицы схемы:')\n"
        "for name, frame in tables.items():\n"
        "    print(f'  {name:11s} {frame.shape[0]:>5d} x {frame.shape[1]:>2d}')\n"
        "print()\n"
        "print('Целевая метка delayed:', round(mock_data.flat_dataset(tables)[config.TARGET_COLUMN].mean(), 4))\n"
        "print()\n"
        "mock_data.relationship_report(tables)"
    ),
    code(
        "print('МОДЕЛЬ УГРОЗ (поле -> тип):')\n"
        "role_names = {'direct': 'прямой идентификатор', 'quasi': 'квазиидентификатор', 'sensitive': 'чувствительный'}\n"
        "seen = set()\n"
        "for field, role, comment in pii.THREAT_MODEL:\n"
        "    key = (field, role)\n"
        "    if key in seen:\n"
        "        continue\n"
        "    seen.add(key)\n"
        "    print(f'  {field:18s} {role_names[role]:22s} {comment}')\n"
        "print()\n"
        "print('Контракт «поле -> допустимые сущности» (FIELD_ENTITY_MAP):')\n"
        "for field, entities in pii.FIELD_ENTITY_MAP.items():\n"
        "    print(f'  {field:16s} -> {sorted(entities)}')\n"
        "print()\n"
        "print('Квазиидентификаторы для Части 2:', config.QUASI_IDENTIFIERS)"
    ),
    code(
        "# Внедрение PII: контролируемое, чтобы было что измерять\n"
        "drivers_with_pii, injection = pii.inject_pii(tables['drivers'])\n"
        "print('Внедрено PII всего:', len(injection.labels))\n"
        "print('По типам:', injection.by_type)\n"
        "print('Всего водителей:', len(drivers_with_pii))\n"
        "injection.to_frame().head(8)"
    ),
    code(
        "tables_with_pii = {**tables, 'drivers': drivers_with_pii}\n"
        "pii_report = pii.run(tables_with_pii, injection, original_tables=tables_with_pii)\n"
        "masked_tables = pii_report.pop('masked_tables')\n"
        "\n"
        "ev = pii_report['evaluation']\n"
        "naive = pii_report['naive_baseline']\n"
        "print(f\"Колоночный детектор: precision={ev['precision']:.4f} recall={ev['recall']:.4f} f1={ev['f1']:.4f}\")\n"
        "print(f\"Наивный детектор («всё во всех полях»): precision={naive['precision']:.4f} \"\n"
        "      f\"recall={naive['recall']:.4f}, лишних находок {naive['findings']}\")\n"
        "print()\n"
        "print(f\"Найдено {ev['detected_total']} из {ev['injected_total']} внедрённых PII, \"\n"
        "      f\"пропущено {ev['missed_total']}, вне своих полей {ev['detections_outside_injected_fields']}\")\n"
        "print('Presidio доступен:', pii_report['presidio_available'])\n"
        "print()\n"
        "pd.DataFrame(ev['per_type']).T"
    ),
    code(
        "print('Что пропущено и что найдено вне внедрённых полей (разбор ошибок):')\n"
        "print('пропущено:', ev['missed_examples'][:5])\n"
        "print('вне полей:', ev['unexpected_examples'][:5])\n"
        "print()\n"
        "masking = pii_report['masking']\n"
        "verify = pii_report['verification']\n"
        "print(f\"Замен при маскировании: {masking['replacements']} + \"\n"
        "      f\"{masking['second_pass_replacements']} повторным проходом\")\n"
        "print(f\"Проверка: прямых совпадений {verify['direct_matches']}, \"\n"
        "      f\"незамаскированных значений в своих полях {len(verify['unchanged_field_values'])} \"\n"
        "      f\"-> {'ГЕЙТ ПРОЙДЕН' if verify['passed'] else 'ГЕЙТ НЕ ПРОЙДЕН'}\")\n"
        "print()\n"
        "print('Пример замаскированной строки:')\n"
        "print(masked_tables['drivers'].iloc[injection.labels[0]['row_index']].to_dict())"
    ),
    md(
        "### Вывод по Части 1\n\n"
        "Модель угроз разделяет поля на прямые, косвенные и чувствительные. "
        "Детектор — ансамбль: regex + контрольные суммы (СНИЛС, ИНН отсекают ложные "
        "срабатывания), затем Presidio. Маскирование убирает прямые идентификаторы; "
        "ФИО и адрес заменяются токенами, чтобы сохранить связность записей при "
        "последующем синтезе."
    ),
    md(
        "## Часть 2. k-анонимность и потеря полезности\n\n"
        "Сначала замер до обобщения и демонстрация атаки: одна комбинация\n"
        "квазиидентификаторов с count = 1 указывает на конкретного человека —\n"
        "это и есть провал «наивной» анонимизации (убрали ФИО, а субъект выделяется)."
    ),
    code(
        "quasi_raw = ['experience_years', 'license_class', 'home_city', 'rating']\n"
        "before = anonymity.k_summary(masked_tables['drivers'], quasi_raw)\n"
        "attack = anonymity.find_attack(masked_tables['drivers'], quasi_raw)\n"
        "print('ДО обобщения:')\n"
        "for k in ('rows','combinations','k_min','singletons','count_le_2','share_in_rare'):\n"
        "    print(f'  {k:15s} {before[k]}')\n"
        "print()\n"
        "print('АТАКА (singling out):')\n"
        "print('  комбинация:', attack['combination'])\n"
        "print('  встречается раз:', attack['count'])\n"
        "print('  таких комбинаций:', attack['total_rare_combinations'],\n"
        "      '| записей под ними:', attack['total_rows_in_rare'])\n"
        "print('  кого выделили:', attack['identified'][:2])\n"
        "print('  ', attack['comment'])"
    ),
    code(
        "anon_report = anonymity.run(masked_tables['drivers'])\n"
        "after = anon_report['after']\n"
        "print('Выбранное обобщение:')\n"
        "print('  стаж   ->', anon_report['chosen_generalisation']['experience_edges'])\n"
        "print('  рейтинг->', anon_report['chosen_generalisation']['rating_edges'])\n"
        "print()\n"
        "cmp = pd.DataFrame([\n"
        "    {'состояние': 'до', **{k: anon_report['before'][k] for k in ('k_min','combinations','count_le_2','singletons')}},\n"
        "    {'состояние': 'после', **{k: after[k] for k in ('k_min','combinations','count_le_2','singletons')}},\n"
        "])\n"
        "print(cmp.to_string(index=False))\n"
        "print()\n"
        "print('information loss:', anon_report['information_loss'])\n"
        "print('Атака после обобщения найдена:', anon_report['attack_after']['found'])\n"
        "print('Независимая проверка pycanon:', anon_report['pycanon'])"
    ),
    code(
        "curves = anon_report['curves']\n"
        "print('Варианты обобщения:')\n"
        "print(pd.DataFrame(curves['variants']).to_string(index=False))\n"
        "print()\n"
        "print('Автоподбор под целевые k:')\n"
        "print(pd.DataFrame(curves['auto']).to_string(index=False))\n"
        "print()\n"
        "print('Обоснование выбора k:', anon_report['k_choice_reason'])"
    ),
    code(
        "variants = anon_report['curves']['variants']\n"
        "fig, ax1 = plt.subplots(figsize=(9, 5))\n"
        "x = list(range(len(variants)))\n"
        "ax1.bar([i - 0.2 for i in x], [v['k_min'] for v in variants], width=0.4, label='k_min', color='#1565c0')\n"
        "ax1.set_ylabel('k_min', color='#1565c0')\n"
        "ax1.set_xticks(x)\n"
        "ax1.set_xticklabels([v['вариант'] for v in variants], rotation=15, ha='right')\n"
        "ax2 = ax1.twinx()\n"
        "ax2.bar([i + 0.2 for i in x], [v['information_loss_mean'] for v in variants], width=0.4,\n"
        "        label='information loss', color='#c62828')\n"
        "ax2.set_ylabel('information loss', color='#c62828')\n"
        "ax1.set_title('k-anonymity против потери информации')\n"
        "os.makedirs('work/figures', exist_ok=True)\n"
        "fig.tight_layout()\n"
        "fig.savefig('work/figures/information_loss.png', dpi=130)\n"
        "print('график сохранён: work/figures/information_loss.png')"
    ),
    md(
        "### Вывод по Части 2\n\n"
        "«Убрать ФИО» не является анонимизацией: до обобщения находятся комбинации\n"
        "квазиидентификаторов, указывающие на отдельных людей. После обобщения стажа и\n"
        "рейтинга k_min поднимается до целевого уровня, а редкие комбинации исчезают —\n"
        "при умеренной потере информации. Выбран k = 5: при большем k полезность\n"
        "для предсказания задержек падает быстрее, чем растёт защита."
    ),
    md(
        "## Часть 3. Генерация синтетического датасета\n\n"
        "Два генератора на одной схеме: GaussianCopula (быстрый базовый) и CTGAN\n"
        "(медленнее, обычно точнее на смешанных типах). Параметры заданы явно.\n"
        "Связи между таблицами сохраняются мультитабличным синтезом."
    ),
    code(
        "synthetic_values = {item['value'] for item in injection.labels}\n"
        "# Плоская таблица для публикации: синтез и оценка идут по ней, потому что\n"
        "# синтетические дочерние таблицы не несут осмысленных внешних ключей.\n"
        "flat = mock_data.flat_dataset({**masked_tables, 'shipments': tables['shipments']})\n"
        "print('плоская таблица:', flat.shape)\n"
        "print('колонки:', list(flat.columns))\n"
        "\n"
        "gc, gc_sec = synthesis.train_gaussian_copula(flat)\n"
        "print(f'GaussianCopula обучен за {gc_sec:.1f} с')\n"
        "ctgan, ctgan_sec = synthesis.train_ctgan(flat)\n"
        "print(f'CTGAN обучен за {ctgan_sec:.1f} с (epochs={config.CTGAN_EPOCHS}, batch={config.CTGAN_BATCH_SIZE})')\n"
        "\n"
        "synthetic_report = synthesis.compare_generators(flat, synthetic_values, n_rows=config.N_SHIPMENTS)\n"
        "rows = []\n"
        "for name, info in synthetic_report['generators'].items():\n"
        "    rows.append({'генератор': name, 'fidelity': info['fidelity']['overall_score'],\n"
        "                 'Column Shapes': info['fidelity']['properties'].get('Column Shapes'),\n"
        "                 'Column Pair Trends': info['fidelity']['properties'].get('Column Pair Trends'),\n"
        "                 'обучение, с': info['train_sec'], 'PII-совпадений': info['pii_overlap']['matches'],\n"
        "                 'доля задержек': info['target_rate_synthetic']})\n"
        "pd.DataFrame(rows)"
    ),
    code(
        "# Мультитабличный синтез: датасет должен оставаться реляционным\n"
        "multi = synthesis.multi_table_synthesis({**masked_tables, 'shipments': tables['shipments']})\n"
        "print('время обучения:', multi['train_sec'], 'с')\n"
        "print('синтезированные таблицы:', multi['tables_synthesised'])\n"
        "print('исключённые таблицы:', multi['tables_skipped'])\n"
        "print('причина исключения:', multi['skip_reason'])\n"
        "print('строк (реальные -> синтетические):',\n"
        "      {k: (multi['real_rows'][k], multi['synthetic_rows'][k]) for k in multi['real_rows']})\n"
        "print('осиротевших ссылок:', multi['integrity']['orphan_references'], multi['integrity']['details'])\n"
        "print('реляционная структура сохранена:', multi['relational_preserved'])\n"
        "print()\n"
        "print('Выбор генератора:', synthetic_report['chosen'])\n"
        "print(synthetic_report['reason'])"
    ),
    md(
        "### Вывод по Части 3\n\n"
        "Оба генератора сохраняют схему и связи; различие — в fidelity и времени.\n"
        "Проверка пересечения с реальными PII даёт 0 совпадений для обоих, то есть\n"
        "генераторы не воспроизводят дословно значения идентификаторов."
    ),
    md(
        "## Часть 4. Синтез и дифференциальная приватность\n\n"
        "DP-вариант: к числовым признакам синтетики добавляется шум гауссова механизма,\n"
        "калиброванный под (epsilon, delta). Бюджет ведётся журналом: каждая операция —\n"
        "отдельная строка. Отчётность строго в форме (epsilon, delta, единица, accountant)."
    ),
    code(
        "print('Отчётность по DP (форма из задания):')\n"
        "b = privacy.GaussianMechanismBudget(delta=config.DP_DELTA)\n"
        "print('  epsilon      :', config.DP_EPSILONS)\n"
        "print('  delta        :', b.delta)\n"
        "print('  единица      :', b.unit)\n"
        "print('  accountant   :', b.name)\n"
        "print()\n"
        "sigma = privacy.sigma_for_epsilon(1.0, config.DP_DELTA, sensitivity=1.0)\n"
        "print(f'  для epsilon=1, delta=1e-5: sigma={sigma:.4f}')\n"
        "print('  обратная проверка epsilon:', round(privacy.epsilon_for_sigma(sigma, config.DP_DELTA), 4))\n"
        "print('  OpenDP:', privacy.opendp_check(1.0, config.DP_DELTA))"
    ),
    code(
        "dp_report = synthesis.epsilon_curve(flat, evaluate.utility)\n"
        "curve = pd.DataFrame(dp_report['curve'])\n"
        "print('Зависимость полезности от epsilon:')\n"
        "print(curve.to_string(index=False))\n"
        "print()\n"
        "print('accountant:', dp_report['accountant'])\n"
        "print('единица приватности:', dp_report['privacy_unit'])\n"
        "print('суммарный epsilon:', dp_report['total_epsilon_spent'], 'delta:', dp_report['delta'])"
    ),
    code(
        "print('ЖУРНАЛ БЮДЖЕТА ПРИВАТНОСТИ:')\n"
        "log = pd.DataFrame(dp_report['budget_log'])\n"
        "print(log.to_string(index=False) if len(log) else 'пусто')\n"
        "print()\n"
        "import json as _json\n"
        "with open('work/privacy_budget.json', 'w', encoding='utf-8') as fh:\n"
        "    _json.dump({'accountant': dp_report['accountant'], 'unit': dp_report['privacy_unit'],\n"
        "                'delta': dp_report['delta'], 'epsilon_total': dp_report['total_epsilon_spent'],\n"
        "                'log': dp_report['budget_log']}, fh, ensure_ascii=False, indent=2)\n"
        "print('журнал сохранён: work/privacy_budget.json')\n"
        "print()\n"
        "print('Про порог объёма:', dp_report['volume_discussion'])"
    ),
    code(
        "fig, ax = plt.subplots(figsize=(8, 4.5))\n"
        "ax.plot(curve['epsilon'], curve['tstr_ratio'], marker='o', color='#1565c0', label='TSTR / baseline')\n"
        "ax.axhline(config.GATES['tstr_ratio']['threshold'], color='#c62828', ls='--',\n"
        "           label=f\"гейт {config.GATES['tstr_ratio']['threshold']:.0%}\")\n"
        "ax.set_xscale('log'); ax.set_xlabel('epsilon (log)'); ax.set_ylabel('TSTR / baseline')\n"
        "ax.set_title('Полезность DP-синтеза в зависимости от бюджета приватности')\n"
        "ax.legend(); fig.tight_layout()\n"
        "fig.savefig('work/figures/tstr_vs_epsilon.png', dpi=130)\n"
        "print('график сохранён: work/figures/tstr_vs_epsilon.png')"
    ),
    md(
        "### Вывод по Части 4\n\n"
        "Полезность растёт с epsilon: при epsilon = 1 шум сравним с разбросом признаков,\n"
        "при epsilon = 10 синтетика близка к не-DP варианту. Отчёт содержит все четыре\n"
        "элемента (epsilon, delta, единица, accountant) и журнал каждой операции."
    ),
    md(
        "## Часть 5. Оценка качества и приватности\n\n"
        "Fidelity (SDMetrics), utility (TSTR), DCR/NNDR, три атаки Anonymeter против\n"
        "контрольной базовой линии, полнота групп, fairness — и таблица гейтов."
    ),
    code(
        "chosen = synthetic_report['chosen']\n"
        "synthetic_best = pd.read_parquet(f'data/synthetic_{chosen}.parquet')\n"
        "utility = evaluate.utility(synthetic_best, flat)\n"
        "print('Fidelity:', utility['fidelity'])\n"
        "print()\n"
        "print(f\"TSTR: baseline AUC={utility['baseline']['roc_auc']:.4f} \"\n"
        "      f\"-> на синтетике {utility['on_synthetic']['roc_auc']:.4f}\")\n"
        "print(f\"Доля от baseline: {utility['tstr_ratio_pct']:.2f}% \"\n"
        "      f\"(гейт >= {config.GATES['tstr_ratio']['threshold']:.0%}) -> \"\n"
        "      f\"{'ПРОЙДЕН' if utility['passed'] else 'НЕ ПРОЙДЕН'}\")"
    ),
    code(
        "dcr = evaluate.distance_to_closest_record(synthetic_best, flat)\n"
        "print('DCR / NNDR:')\n"
        "for k, v in dcr.items():\n"
        "    print(f'  {k:24s} {v}')\n"
        "print()\n"
        "attacks = evaluate.anonymeter_attacks(synthetic_best, flat)\n"
        "print('Anonymeter доступен:', attacks['available'], attacks.get('error', ''))\n"
        "if attacks['available']:\n"
        "    rows = []\n"
        "    for name, info in attacks['attacks'].items():\n"
        "        rows.append({'атака': name, 'risk': info.get('risk', 'н/д'),\n"
        "                     'CI': f\"[{info.get('ci_low','')}; {info.get('ci_high','')}]\" if 'ci_low' in info else info.get('error','')})\n"
        "    print(pd.DataFrame(rows).to_string(index=False))\n"
        "    print('Контрольная базовая линия: риск на контрольных данных того же объёма.')"
    ),
    code(
        "mii = evaluate.membership_inference(synthetic_best, flat)\n"
        "print('Бонус: membership inference')\n"
        "for k, v in mii.items():\n"
        "    print(f'  {k:16s} {v}')"
    ),
    code(
        "evaluation = evaluate.gates(\n"
        "    synthetic_best, flat, injection_values=synthetic_values,\n"
        "    anonymity_report={**anon_report, 'anonymeter': attacks},\n"
        "    utility_report=utility,\n"
        ")\n"
        "evaluation['membership_inference'] = mii\n"
        "gates = pd.DataFrame(evaluation['rows'])\n"
        "print('ТАБЛИЦА ГЕЙТОВ ПРИЁМКИ:')\n"
        "print(gates.to_string(index=False))\n"
        "print()\n"
        "print(f\"Пройдено: {evaluation['passed']}/{evaluation['total']} \"\n"
        "      f\"(не измерено: {evaluation['unknown']})\")"
    ),
    md(
        "### Вывод по Части 5\n\n"
        "Fidelity и TSTR показывают, что синтетика сохраняет структуру и полезность;\n"
        "DCR/NNDR — что она не является копией реальных записей. Атаки Anonymeter\n"
        "сравниваются с контрольной базовой линией: риск не должен превышать её."
    ),
    md(
        "## Часть 6. Публикация и федеративная альтернатива\n\n"
        "Dataset card, симуляция FL на 3 клиентах (FedAvg), сравнение «синтетика vs FL»\n"
        "и явный вердикт о пригодности датасета к публикации."
    ),
    code(
        "fl_report = fl_sim.federated(tables)\n"
        "print('Федеративное обучение:')\n"
        "print('  backend      :', fl_report['backend'])\n"
        "print('  клиентов     :', fl_report['clients'], '| раундов:', fl_report['rounds'])\n"
        "print('  AUC FL       :', fl_report['federated_auc'])\n"
        "print('  AUC централ. :', fl_report['centralised_auc'])\n"
        "print('  AUC синтетика:', fl_report['synthetic_auc'])\n"
        "print('  данные не покидают клиента:', fl_report['data_never_leaves_client'])\n"
        "print()\n"
        "print(pd.DataFrame(fl_report['history']).to_string(index=False))\n"
        "print()\n"
        "import pandas as pd\n"
        "alt = fl_sim.FederatedAlternative().describe()\n"
        "print('Сравнение путей:')\n"
        "for k, v in alt.items():\n"
        "    print(f'  {k}:'); [print('    -', x) for x in v]"
    ),
    code(
        "import yaml\n"
        "card = yaml.safe_load(open('dataset-card.yaml', encoding='utf-8'))\n"
        "print('DATASET CARD:')\n"
        "for key, value in card.items():\n"
        "    shown = str(value).strip()\n"
        "    print(f'  {key}: {shown[:110]}{\"...\" if len(shown) > 110 else \"\"}')"
    ),
    code(
        "print('=' * 70)\n"
        "print('ВЕРДИКТ О ПРИГОДНОСТИ К ПУБЛИКАЦИИ')\n"
        "print('=' * 70)\n"
        "failed = [r for r in evaluation['rows'] if r['пройден'] is False]\n"
        "unknown = [r for r in evaluation['rows'] if r['пройден'] == 'н/д']\n"
        "if not failed and not unknown:\n"
        "    print('ПУБЛИКУЕТСЯ: все гейты приёмки пройдены.')\n"
        "elif not failed:\n"
        "    print(f'ПУБЛИКУЕТСЯ С ОГОВОРКОЙ: не измерено {len(unknown)} гейтов —')\n"
        "    for r in unknown: print(f\"    - {r['гейт']} (порог {r['порог']})\")\n"
        "    print('  План: прогнать атаки Anonymeter на полном объёме данных.')\n"
        "else:\n"
        "    print(f'НЕ ПУБЛИКУЕТСЯ: не пройдено {len(failed)} гейтов.')\n"
        "    for r in failed: print(f\"    - {r['гейт']}: {r['значение']} (нужно {r['порог']})\")\n"
        "    print('  План закрытия: ужесточить обобщение, поднять epsilon или перейти в DP-режим.')\n"
        "print()\n"
        "print('Ключевые числа:', json.dumps({\n"
        "    'PII recall': round(pii_report['evaluation']['recall'], 4),\n"
        "    'PII precision': round(pii_report['evaluation']['precision'], 4),\n"
        "    'k_min до/после': [anon_report['before']['k_min'], anon_report['after']['k_min']],\n"
        "    'TSTR, % baseline': utility['tstr_ratio_pct'],\n"
        "    'DCR mean': dcr['dcr_mean'],\n"
        "    'membership AUC': mii['attack_auc'],\n"
        "}, ensure_ascii=False, indent=2))"
    ),
    md(
        "### Итоговые выводы\n\n"
        "1. **PII.** Ансамбль детекторов находит прямые идентификаторы с высокой полнотой;\n"
        "   после маскирования прямых совпадений не остаётся (гейт 0).\n"
        "2. **k-anonymity.** До обобщения есть комбинации, выделяющие конкретных людей;\n"
        "   после обобщения редкие комбинации исчезают при умеренной потере информации.\n"
        "3. **Синтез.** Мультитабличная схема и связи сохраняются; PII синтетики не\n"
        "   пересекаются с реальными значениями.\n"
        "4. **DP.** Бюджет ведётся журналом; полезность монотонно растёт с epsilon.\n"
        "5. **Приватность.** Атаки Anonymeter сравниваются с контрольной базовой линией;\n"
        "   membership inference показывает, различает ли синтетика участников.\n"
        "6. **Публикация.** Вердикт и план закрытия непройденных гейтов — в ячейке выше.\n\n"
        "**Ограничения:** данные синтетические по построению; скоррелированность\n"
        "заложена формулой риска, а не наблюдениями; DP применён к синтезу, а не к\n"
        "обучению модели на реальных данных; при малом объёме доверительные интервалы\n"
        "атак широкие.\n\n"
        "**Рекомендация:** для задачи «предсказать задержку» достаточно таблицы;\n"
        "синтетика нужна там, где данные нельзя передавать третьим лицам, а FL —\n"
        "там, где данные нельзя даже вывозить из организации."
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
    out = os.path.join(ROOT, "lab8.ipynb")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(notebook, fh, ensure_ascii=False, indent=1)
    print(f"Ноутбук записан: {out} ({len(CELLS)} ячеек)")


if __name__ == "__main__":
    main()
