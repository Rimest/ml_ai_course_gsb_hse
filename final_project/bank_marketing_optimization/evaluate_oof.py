"""Audit the delivered temporal OOF scores and evaluate the agreed call budgets.

Usage: python evaluate_oof.py /path/to/final /path/to/uci.zip
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

MODELS = ("logreg", "forest", "catboost")


def load_dev(archive, protocol):
    member = "bank-additional/bank-additional-full.csv"
    with ZipFile(archive) as outer:
        inner_bytes = outer.read("bank-additional.zip")
    with ZipFile(io.BytesIO(inner_bytes)) as inner:
        # Check the canonical file as bytes. Parse only the dev prefix.
        with inner.open(member) as source:
            checksum = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
            if checksum.hexdigest() != protocol.CSV_SHA256:
                raise ValueError("CSV SHA-256 differs from part1.py")
        with inner.open(member) as source:
            reader = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig"), delimiter=";")
            if tuple(reader.fieldnames) != protocol.RAW_FIELDS:
                raise ValueError("Unexpected CSV schema")
            dev = []
            for i, row in enumerate(islice(reader, protocol.VALIDATION_END)):
                features = {field: row[field] for field in protocol.MODEL_FIELDS}
                for field in ("age", "previous"):
                    features[field] = int(features[field])
                dev.append(dict(features, row_id=i, month=row["month"], y={"no": 0, "yes": 1}[row["y"]]))
    if len(dev) != protocol.VALIDATION_END:
        raise ValueError("The dev prefix is incomplete")
    return dev


def validate_oof(artifacts, dev, protocol):
    start = protocol.TRAIN_END
    validation = dev[start:]
    month_starts = [
        row["row_id"] for left, row in zip(validation, validation[1:])
        if left["month"] != row["month"]
    ]
    cut = min(month_starts, key=lambda i: abs(i - start - len(validation) / 2))
    bounds = [(start, cut), (cut, len(dev))]
    if dev[start - 1]["month"] == dev[start]["month"]:
        raise ValueError("Train/validation cut falls inside a month")
    windows = json.loads((artifacts / "scores_dev_oof_windows.json").read_text())
    expected = [
        dict(window=i, fit_row_ids=[0, lower - 1], score_row_ids=[lower, upper - 1],
             score_months=list(dict.fromkeys(row["month"] for row in dev[lower:upper])))
        for i, (lower, upper) in enumerate(bounds, 1)
    ]
    if windows != expected:
        raise ValueError("OOF metadata differs from the temporal windows in dev")
    with (artifacts / "scores_dev_oof.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames) != ("row_id", *MODELS):
            raise ValueError("Unexpected OOF score columns")
        records = list(reader)
    ids = [int(row["row_id"]) for row in records]
    if ids != list(range(start, len(dev))):
        raise ValueError("OOF rows must cover validation exactly, once, in chronological order")
    scores = {
        model: {row_id: float(row[model]) for row_id, row in zip(ids, records)}
        for model in MODELS
    }
    if any(not math.isfinite(p) or not 0 <= p <= 1 for model in scores.values() for p in model.values()):
        raise ValueError("OOF predictions must be finite probabilities")
    return validation, bounds, scores


def evaluate(rows, scores, scope, protocol):
    policies = {
        model: {row["row_id"]: scores[model][row["row_id"]] for row in rows}
        for model in MODELS
    }
    policies.update(history=protocol.segment_scores(rows), random=None)
    for fraction in protocol.BUDGET_FRACTIONS:
        metrics = {
            policy: protocol.evaluate_policy(rows, predictions, fraction)
            for policy, predictions in policies.items()
        }
        random, history = metrics["random"], metrics["history"]
        for policy, values in metrics.items():
            yield dict(
                scope=scope, fraction=fraction, policy=policy, rows=len(rows), **values,
                delta_j_random=values["value"] - random["value"],
                delta_j_history=values["value"] - history["value"],
                success=protocol.success_at_same_budget(values, random, history),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    import part1 as protocol

    dev = load_dev(args.archive, protocol)
    validation, bounds, scores = validate_oof(args.project / "artifacts", dev, protocol)
    scopes = {f"window_{i}": dev[lower:upper] for i, (lower, upper) in enumerate(bounds, 1)}
    scopes["combined"] = validation
    matrix = []
    for scope, rows in scopes.items():
        queues = list(protocol._queues(rows))
        print(scope, len(rows), sum(row["y"] for row in rows), "queue lengths:", [len(q) for q in queues])
        matrix.extend(evaluate(rows, scores, scope, protocol))
    output = Path(__file__).with_name("oof_comparison.csv")
    with output.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=matrix[0].keys())
        writer.writeheader()
        writer.writerows(matrix)
    candidates = [row for row in matrix if row["scope"] == "combined" and row["policy"] in MODELS]
    # Exact ties favor fewer calls, then the order of MODELS.
    winner = max(candidates, key=lambda row: (row["value"], -row["fraction"], -MODELS.index(row["policy"])))
    print("Combined J winner:", winner)


if __name__ == "__main__":
    main()
