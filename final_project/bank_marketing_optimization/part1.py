"""Data preparation and offline evaluation for the UCI Bank Marketing project."""

import csv
import hashlib
import io
import math
import os
from collections import Counter
from fractions import Fraction
from itertools import groupby, islice
from numbers import Real
from pathlib import Path
from statistics import quantiles
from urllib.request import urlopen
from zipfile import ZipFile

UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
ROW_COUNT = 41_188
TRAIN_END = 24_064
VALIDATION_END = 30_430
FOLD_BOUNDARIES = (7_763, 12_137, 18_822, TRAIN_END)

INT_FIELDS = ("age", "duration", "campaign", "pdays", "previous")
MACRO_FIELDS = ("emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed")
RAW_FIELDS = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", *MACRO_FIELDS, "y",
)
MODEL_FIELDS = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "previous", "poutcome",
)

QUEUE_SIZE = 500
BUDGET_FRACTIONS = (0, 0.05, 0.10, 0.15, 0.20)
SEED = 42
CALL_COST = 5
DEPOSIT_VALUE = 50
MIN_LIFT_VS_RANDOM = 1.20


def load_dataset(archive_path=None, *, development_only=False):
    """Validate the official CSV and parse the dev prefix or the complete dataset."""
    archive_path = archive_path or os.environ.get("BANK_MARKETING_ARCHIVE")
    if archive_path:
        archive = Path(archive_path).read_bytes()
    else:
        with urlopen(UCI_URL, timeout=30) as response:
            archive = response.read()

    with ZipFile(io.BytesIO(archive)) as outer:
        nested = outer.read("bank-additional.zip")
    with ZipFile(io.BytesIO(nested)) as inner:
        raw_csv = inner.read("bank-additional/bank-additional-full.csv")
    if hashlib.sha256(raw_csv).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected SHA-256 for bank-additional-full.csv")

    reader = csv.DictReader(
        io.TextIOWrapper(io.BytesIO(raw_csv), encoding="utf-8-sig", newline=""),
        delimiter=";",
    )
    if tuple(reader.fieldnames or ()) != RAW_FIELDS:
        raise ValueError("Unexpected columns for bank-additional-full.csv")

    expected_count = VALIDATION_END if development_only else ROW_COUNT
    source_rows = islice(reader, expected_count) if development_only else reader
    records = []
    for row_id, row in enumerate(source_rows):
        for field in INT_FIELDS:
            row[field] = int(row[field])
        for field in MACRO_FIELDS:
            row[field] = float(row[field])
        row["y"] = {"yes": 1, "no": 0}[row["y"]]
        row["row_id"] = row_id
        records.append(row)
    if len(records) != expected_count:
        raise ValueError("Unexpected number of rows for bank-additional-full.csv")
    return records


def chronological_split(rows):
    """Use the locked month boundaries on the original UCI row sequence."""
    if len(rows) != ROW_COUNT or any(row["row_id"] != i for i, row in enumerate(rows)):
        raise ValueError("The split requires the full CSV in its original row order")
    for boundary in (*FOLD_BOUNDARIES, VALIDATION_END):
        if rows[boundary - 1]["month"] == rows[boundary]["month"]:
            raise ValueError("A split boundary falls inside a month")
    return rows[:TRAIN_END], rows[TRAIN_END:VALIDATION_END], rows[VALIDATION_END:]


def make_features(rows):
    """Return only fields assumed available before an outbound campaign call."""
    return [{field: row[field] for field in MODEL_FIELDS} for row in rows]


def audit_dataset(rows):
    """Describe the raw file before preprocessing, excluding the technical row ID."""
    if not rows:
        raise ValueError("The audit needs at least one row")

    fields = tuple(field for field in rows[0] if field != "row_id")
    unknown = Counter()
    blanks = Counter()
    for row in rows:
        for field in fields:
            value = row[field]
            if value == "unknown":
                unknown[field] += 1
            if value is None or value == "":
                blanks[field] += 1

    numeric = {}
    for field in (*INT_FIELDS, *MACRO_FIELDS):
        values = [row[field] for row in rows if isinstance(row.get(field), Real)]
        if len(values) < 2:
            continue
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        iqr = q3 - q1
        outside = None
        if iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outside = sum(value < low or value > high for value in values)
        numeric[field] = {"min": min(values), "max": max(values), "outside_iqr": outside}

    unique_rows = {tuple(row[field] for field in fields) for row in rows}
    return {
        "rows": len(rows),
        "labels": dict(Counter(row["y"] for row in rows)),
        "blanks": dict(blanks),
        "unknown": dict(unknown),
        "duplicate_rows": len(rows) - len(unique_rows),
        "numeric": numeric,
        "pdays_999": sum(row.get("pdays") == 999 for row in rows),
        "pdays_999_with_history": sum(
            row.get("pdays") == 999 and row.get("previous", 0) > 0 for row in rows
        ),
        "duration_zero": sum(row.get("duration") == 0 for row in rows),
    }


def segment_scores(rows):
    """Prioritize records with a successful outcome of a previous campaign."""
    return {row["row_id"]: int(row["poutcome"] == "success") for row in rows}


def _queues(rows):
    for _, month_rows in groupby(rows, key=lambda row: row["month"]):
        month_rows = list(month_rows)
        for start in range(0, len(month_rows), QUEUE_SIZE):
            yield month_rows[start:start + QUEUE_SIZE]


def _tie_key(row_id):
    return hashlib.sha256(f"{SEED}:{row_id}".encode("ascii")).digest()


def _average_precision(labels, scores, positives):
    if not positives:
        return 0.0
    ranked = sorted(labels, key=scores.__getitem__, reverse=True)
    seen = found = 0
    ap = 0.0
    for _, tied in groupby(ranked, key=scores.__getitem__):
        tied = list(tied)
        group_positives = sum(labels[row_id] for row_id in tied)
        seen += len(tied)
        found += group_positives
        ap += (group_positives / positives) * (found / seen)
    return ap


def evaluate_policy(rows, scores=None, fraction=0.20, call_cost=CALL_COST, deposit_value=DEPOSIT_VALUE):
    """Measure a ranked policy or the analytic random baseline at the same integer K."""
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, Real)
        or not math.isfinite(fraction)
        or not 0 <= fraction <= 1
    ):
        raise ValueError("fraction must be finite and in [0, 1]")
    for amount in (call_cost, deposit_value):
        if not isinstance(amount, Real) or not math.isfinite(amount) or amount < 0:
            raise ValueError("Scenario amounts must be finite and non-negative")

    ids = [row["row_id"] for row in rows]
    if not ids or any(left >= right for left, right in zip(ids, ids[1:])):
        raise ValueError("Expected nonempty records in original row order with distinct row IDs")
    labels = {row["row_id"]: row["y"] for row in rows}
    if any(label not in (0, 1) for label in labels.values()):
        raise ValueError("Expected binary 0/1 outcomes")
    if scores is not None:
        if scores.keys() != labels.keys():
            raise ValueError("Scores must contain exactly one value per row_id")
        if any(not isinstance(score, Real) or not math.isfinite(score) for score in scores.values()):
            raise ValueError("Scores must be finite numbers")

    # Preserve an exact floor for values such as 0.29 × 100.
    budget_fraction = Fraction(str(fraction))
    calls = 0
    deposits = 0
    expected_by_chance = 0.0
    for queue in _queues(rows):
        n = len(queue)
        k = int(budget_fraction * n)
        calls += k
        expected_by_chance += k * sum(row["y"] for row in queue) / n
        if scores is not None and k:
            queue_ids = (row["row_id"] for row in queue)
            ranked = sorted(queue_ids, key=lambda row_id: (_tie_key(row_id), row_id))
            ranked.sort(key=scores.__getitem__, reverse=True)
            deposits += sum(labels[row_id] for row_id in ranked[:k])
    if scores is None:
        deposits = expected_by_chance

    positives = sum(labels.values())
    prevalence = positives / len(rows)
    precision = deposits / calls if calls else 0.0
    ap = prevalence if scores is None else _average_precision(labels, scores, positives)
    return {
        "calls": calls,
        "deposits": deposits,
        "precision": precision,
        "recall": deposits / positives if positives else 0.0,
        "lift": precision / prevalence if prevalence else 0.0,
        "lift_vs_random": deposits / expected_by_chance if expected_by_chance else 0.0,
        "value": deposit_value * deposits - call_cost * calls,
        "average_precision": ap,
    }


def choose_policy_fraction(validation_rows, validation_scores):
    """Select budget share on validation by J, favoring fewer calls on ties."""
    candidates = {
        fraction: evaluate_policy(validation_rows, validation_scores, fraction)
        for fraction in BUDGET_FRACTIONS
    }
    chosen = max(candidates, key=lambda fraction: (candidates[fraction]["value"], -fraction))
    return chosen, candidates


def success_at_same_budget(model, random, segment):
    """Check the project business target in the base scenario."""
    if len({model["calls"], random["calls"], segment["calls"]}) != 1:
        raise ValueError("Success criteria compare policies at the same call budget")
    return (
        model["calls"] > 0
        and model["lift_vs_random"] >= MIN_LIFT_VS_RANDOM
        and model["value"] > max(0, random["value"], segment["value"])
    )
