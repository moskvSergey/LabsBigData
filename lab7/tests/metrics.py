"""ЛР-7. Печать блока ## METRICS ## из готовых отчётов work/*.json."""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_requirements  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="")
    args = ap.parse_args()
    if args.work_dir:
        os.environ["WORK_DIR"] = os.path.abspath(args.work_dir)

    join_report = check_requirements._read("join_report.json")
    qc = check_requirements._read("qc_embeddings.json")
    configs = check_requirements._read("configs_report.json")
    vec = check_requirements._read("vector_search.json")

    if not (join_report and qc and configs and vec):
        print("## METRICS ##")
        print("METRICS_READY=False  # нужны work/join_report.json, qc_embeddings.json,"
              " configs_report.json, vector_search.json")
        return 2

    check_requirements.print_metrics(join_report, qc, configs, vec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
