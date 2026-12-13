"""Чтение handoff по контракту части 1 и воспроизведение при его отсутствии."""

import os
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient
from sklearn.metrics import average_precision_score, roc_auc_score

from notebooks.part1_contract import exact_join, load_development, read_manifest, read_table


EXPECTED_COUNTS = {
    "train": 157_993, "val_model": 71_955, "val_cal": 40_595, "val_rule": 50_020, "test": 283_026,
}
DEV_FILES = (
    "manifest.json", "features_dev.csv.gz", "targets_dev.csv.gz", "splits.csv.gz",
    "benchmark_dev.csv.gz",
)


def ensure_handoff(root):
    configured = os.environ.get("LC_HANDOFF_DIR")
    handoff = (
        Path(configured).expanduser().resolve()
        if configured else root / "outputs" / "part1_final" / "handoff"
    )
    missing = [name for name in DEV_FILES if not (handoff / name).is_file()]
    if not missing:
        return handoff
    if configured:
        raise FileNotFoundError(f"В {handoff} отсутствуют файлы: {', '.join(missing)}")

    print("Подготовка handoff из Accepted по ноутбуку части 1.", flush=True)
    notebook = nbformat.read(root / "notebooks" / "01_data_and_economics.ipynb", as_version=4)
    config = next(
        cell for cell in notebook.cells
        if cell.cell_type == "code" and "RUN_REJECTED = True" in cell.source
    )
    config.source = config.source.replace("RUN_REJECTED = True", "RUN_REJECTED = False")
    NotebookClient(notebook, timeout=3600, kernel_name="python3").execute(cwd=str(root))
    return handoff


def load_cohorts(handoff):
    manifest = read_manifest(handoff)
    if not manifest["control_counts_match"] or manifest["split_counts"] != EXPECTED_COUNTS:
        raise ValueError(f"Размеры когорт отличаются от части 1: {manifest['split_counts']}")
    development = load_development(handoff)
    return manifest, {
        split: frame.reset_index(drop=True)
        for split, frame in development.groupby("split", sort=False)
    }


def historical_benchmarks(handoff, cohorts):
    """Ранжирование по FICO и историческому sub_grade на val_model."""
    data = read_table(handoff / "benchmark_dev.csv.gz")
    validation = cohorts["val_model"]
    reference = exact_join(
        validation[["loan_id", "y"]], data.loc[data["loan_id"].isin(validation["loan_id"])],
        "val_model + benchmarks",
    )
    code = reference["sub_grade"].str.strip().str.upper()
    grade = pd.to_numeric(code.str[1:], errors="coerce") + 5 * code.str[0].map(
        {letter: n for n, letter in enumerate("ABCDEFG")}
    )
    scores = {
        "FICO (с обратным знаком)": -pd.to_numeric(reference["fico_mid"]),
        "Lending Club sub_grade": grade.where(code.str.fullmatch(r"[A-G][1-5]", na=False)),
    }
    rows = []
    for name, score in scores.items():
        keep = score.notna()
        y = reference.loc[keep, "y"]
        rows.append({
            "benchmark": name, "n": int(keep.sum()), "coverage": keep.mean(),
            "roc_auc": roc_auc_score(y, score.loc[keep]),
            "average_precision": average_precision_score(y, score.loc[keep]),
        })
    return pd.DataFrame(rows)
