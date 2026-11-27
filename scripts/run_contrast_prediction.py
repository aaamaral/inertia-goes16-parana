"""CLI da ablação calendário versus biofísica do entorno."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from contrast_prediction import write_contrast_prediction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help=(
            "substitui outputs divergentes somente dentro de "
            "tabelas_physical_v1"
        ),
    )
    args = parser.parse_args(argv)
    command = "python " + subprocess.list2cmdline(sys.argv)
    ablation, shap, metadata = write_contrast_prediction(
        args.dataset,
        args.domain_manifest,
        args.table_dir,
        command=command,
        seed=args.seed,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in ablation.itertuples(index=False):
        print(
            f"[RESULT] validation={row.validation}; model={row.model}; "
            f"metric={row.metric}; estimate={row.estimate:.6g}; "
            f"ci95=[{row.ci_low:.6g},{row.ci_high:.6g}]; "
            f"n_pairs={row.n_pairs}; n_cities={row.n_cities}; "
            f"gate_status={row.gate_status}"
        )
    print(
        f"[GATE] status={metadata['gate_status']}; "
        f"reasons={metadata['gate_reasons']}"
    )
    for model, report in metadata["missingness"].items():
        print(
            f"[MISSINGNESS] model={model}; n_input={report['n_input']}; "
            f"n_used={report['n_used']}; "
            f"n_excluded_response={report['n_excluded_response']}; "
            f"n_excluded_predictor={report['n_excluded_predictor']}"
        )
        for variable, detail in report["variables"].items():
            print(
                f"[MISSINGNESS] model={model}; variable={variable}; "
                f"n_missing={detail['n_missing']}; "
                f"policy={detail['policy']}"
            )
    for row in shap.itertuples(index=False):
        print(
            f"[SHAP] family={row.family}; "
            f"mean_abs_shap={row.mean_abs_shap}; rank={row.rank}; "
            f"gate_status={row.gate_status}"
        )
    print(
        f"[OK] tab_contrast_ablation.csv: {len(ablation)} linhas; "
        f"tab_contrast_grouped_shap.csv: {len(shap)} linhas; "
        f"dataset_sha256={metadata['dataset_sha256']}; "
        f"domain_manifest_sha256="
        f"{metadata['domain_manifest_sha256']}; "
        f"paired_contrasts_sha256="
        f"{metadata['paired_contrasts_sha256']}; "
        f"code_sha256={metadata['code_sha256']}; seed={metadata['seed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
