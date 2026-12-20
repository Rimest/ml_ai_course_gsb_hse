"""Дополнительные признаки из чеков. Исходная таблица части 1 не меняется."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from x5_utils import ensure_github_file

KEY = ["client_id", "transaction_id"]
LOYALTY = ["first_redeem_days", "express_spent_mean", "express_spent_sum",
           "regular_month", "spend_per_day", "after_redeem_per_day"]
PURCHASES = ["issue_days_ago", "age", "recency_days", "n_trn", "spend_mean",
             "n_trn_last14d", "spend_last30d"]


def prepare_features(data, loyalty):
    """Собираем 13 полей R-learner из признаков части 1 и таблицы лояльности."""
    columns = [c for c in ["client_id", "part", "treatment_flg", "target"] if c in data]
    return data[columns + PURCHASES].join(loyalty[LOYALTY], on="client_id", validate="one_to_one")


def read_receipts(folder):
    columns = ["client_id", "transaction_id", "transaction_datetime", "purchase_sum",
               "regular_points_received", "regular_points_spent", "express_points_spent"]
    if (folder / "purchases.parquet").exists():
        data = pd.read_parquet(folder / "purchases.parquet", columns=columns)
    else:
        path = ensure_github_file("purchases.csv.gz", folder)
        # Те же типы денежных сумм и баллов, что в 00_prepare_purchases.py.
        types = {name: "float32" for name in columns[3:]}
        chunks = pd.read_csv(path, usecols=columns, dtype=types, chunksize=1_000_000)
        data = pd.concat([chunk.drop_duplicates(KEY)[columns] for chunk in chunks],
                         ignore_index=True)
    # Один чек может попасть в два соседних блока.
    data = data.drop_duplicates(KEY).copy()
    data["client_id"] = data.client_id.astype(str)
    data["transaction_datetime"] = pd.to_datetime(data.transaction_datetime)
    return data


def first_redemption(clients, cutoff):
    """Первое списание с даты выпуска карты до начала кампании."""
    c = clients.set_index("client_id")
    first = c.first_redeem_date
    return first.where((first >= c.first_issue_date) & (first < cutoff)).dt.normalize()


def loyalty_features(receipts, clients, cutoff):
    """Шесть признаков программы лояльности и доля чеков со списанием баллов."""
    first = first_redemption(clients, cutoff)
    r = receipts.loc[receipts.transaction_datetime < cutoff].copy()
    r["day"] = r.transaction_datetime.dt.normalize()
    after = r.day >= r.client_id.map(first)
    r["after_spend"] = r.purchase_sum.where(after, 0)
    start = cutoff - pd.Timedelta(days=29)
    r["regular_month"] = r.regular_points_received.where(r.transaction_datetime > start, 0)
    r["spent"] = (r.regular_points_spent + r.express_points_spent) < 0

    g = r.groupby("client_id")
    days = (g.day.max() - g.day.min()).dt.days + 1
    return pd.DataFrame({
        "first_redeem_days": (cutoff - first).dt.days,
        "express_spent_mean": g.express_points_spent.mean(),
        "express_spent_sum": g.express_points_spent.sum(),
        "regular_month": g.regular_month.sum(),
        "spend_per_day": g.purchase_sum.sum() / days,
        "after_redeem_per_day": g.after_spend.sum() / days,
        "spent_receipt_share": g.spent.mean(),
    })


def load_loyalty(folder, clients, cutoff, rebuild=False):
    metadata = {"receipt_key": KEY, "cutoff": str(cutoff), "version": 2}
    path = folder / "loyalty.parquet"
    check_path = folder / "receipt_check.parquet"
    if path.exists() and check_path.exists() and not rebuild:
        cached = pd.read_parquet(path)
        if cached.attrs == metadata:
            return cached

    receipts = read_receipts(folder)
    # Для сравнения ключей нужна история обоих владельцев в исходном порядке.
    repeated = receipts.duplicated("transaction_id", keep=False)
    affected = receipts.loc[repeated, "client_id"]
    history = receipts[receipts.client_id.isin(affected)].copy()
    history["transaction_id"] = history.transaction_id.astype(str)
    history.to_parquet(check_path, index=False)
    features = loyalty_features(receipts, clients, cutoff)
    features.attrs = metadata
    features.to_parquet(path)
    return features


def relative_features(data):
    """Если чек единственный, интервал и относительная давность неизвестны."""
    return data.assign(relative_recency=data.recency_days / data.avg_gap_days.clip(lower=1))


def old_receipt_features(data, folder, clients, cutoff):
    """Воспроизводим прежние 15 признаков только для сравнения двух ключей."""
    r = pd.read_parquet(folder / "receipt_check.parquet")
    # В прежней схеме первый владелец мог оказаться за пределами train + valid.
    r = r.drop_duplicates("transaction_id")
    r = r[r.client_id.isin(data.client_id) & (r.transaction_datetime < cutoff)].copy()
    if r.empty:
        return data.copy()
    r["days_ago"] = (cutoff - r.transaction_datetime).dt.total_seconds() / 86400
    g = r.groupby("client_id")
    alt = loyalty_features(r, clients[clients.client_id.isin(r.client_id)], cutoff)
    alt["n_trn"] = g.size()
    alt["recency_days"] = g.days_ago.min()
    alt["spend_mean"] = g.purchase_sum.mean()
    alt["avg_gap_days"] = (g.days_ago.max() - g.days_ago.min()) / (g.size() - 1).replace(0, np.nan)
    alt["n_trn_last14d"] = r.days_ago.le(14).groupby(r.client_id).sum()
    alt["spend_last30d"] = r.purchase_sum.where(r.days_ago <= 30, 0).groupby(r.client_id).sum()
    revised = data.set_index("client_id").copy()
    revised.loc[alt.index, alt.columns] = alt
    return relative_features(revised.reset_index().set_axis(data.index))


class AgeRank(TransformerMixin, BaseEstimator):
    """Доля ровесников из обучающей выборки с чеком не выше чека клиента."""

    def fit(self, x, y=None):
        self.checks_ = {age: np.sort(group.spend_mean) for age, group in x.groupby("age")}
        return self

    def transform(self, x):
        rank = pd.Series(np.nan, index=x.index)
        for age, group in x.groupby("age"):
            if age in self.checks_:
                checks = self.checks_[age]
                rank.loc[group.index] = np.searchsorted(checks, group.spend_mean, side="right") / len(checks)
        return x.assign(check_rank=rank)
