"""Часть 1: выборка клиентов, train-период с метками, агрегаты pre-train."""
import glob
import numpy as np
import polars as pl

SEED = 42
RAW, OUT = "data_raw", "data_sample"

COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt",
    "currency_iso_cd", "mcc_code", "pos_cd", "accept_language", "browser_language",
    "timezone", "session_id", "operating_system_type", "battery",
    "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]


def load_part(path, sample_ids):
    lf = (pl.scan_parquet(path).select(COLS)
          .filter(pl.col("customer_id").is_in(sample_ids))
          .with_columns(
              pl.col("session_id").cast(pl.Int64),
              pl.col("event_dttm").str.to_datetime("%Y-%m-%d %H:%M:%S"),
              pl.col("operaton_amt").cast(pl.Float32)))
    return lf.collect()


def main():
    sample_ids = pl.read_csv(f"{OUT}/customer_ids.csv")["customer_id"].to_list()
    labels = pl.read_parquet(f"{RAW}/train_labels.parquet").select("event_id", "target")

    # train: фильтр по клиентам + метки
    parts = [load_part(f, sample_ids) for f in sorted(glob.glob(f"{RAW}/train_part_*.parquet"))]
    train = (pl.concat(parts).join(labels, on="event_id", how="left")
             .with_columns(
                 is_red=(pl.col("target") == 1).fill_null(False).cast(pl.Int8),
                 label_kind=pl.when(pl.col("target") == 1).then(pl.lit("red"))
                              .when(pl.col("target") == 0).then(pl.lit("yellow"))
                              .otherwise(pl.lit("green")))
             .drop("target")
             .sort("customer_id", "event_dttm"))
    train.write_parquet(f"{OUT}/train_sample.parquet")

    print("train строк:", train.height, "| клиентов:", train["customer_id"].n_unique())
    print("дубли event_id:", train.height - train["event_id"].n_unique())
    print(train["label_kind"].value_counts().sort("label_kind"))
    print("доля красных:", train["is_red"].mean())
    print("период:", train["event_dttm"].min(), "-", train["event_dttm"].max())
    print("пропуски по колонкам:\n", train.null_count())
    print(train["operaton_amt"].describe())

    # pre-train: агрегаты на клиента
    pre = []
    for f in sorted(glob.glob(f"{RAW}/pretrain_part_*.parquet")):
        pre.append(load_part(f, sample_ids).group_by("customer_id").agg(
            pl.len().alias("n"),
            pl.col("operaton_amt").sum().alias("amt_sum"),
            pl.col("operaton_amt").max().alias("pre_amt_max"),
            pl.col("channel_indicator_type").n_unique().alias("pre_n_channels"),
            pl.col("operating_system_type").n_unique().alias("pre_n_os"),
            pl.col("event_dttm").min().alias("pre_first_dt"),
            pl.col("event_dttm").max().alias("pre_last_dt")))
    pre = (pl.concat(pre).group_by("customer_id").agg(
               pl.col("n").sum().alias("pre_n_ops"),
               pl.col("amt_sum").sum().alias("amt_sum"),
               pl.col("pre_amt_max").max(),
               pl.col("pre_n_channels").max(),
               pl.col("pre_n_os").max(),
               pl.col("pre_first_dt").min(),
               pl.col("pre_last_dt").max())
           .with_columns((pl.col("amt_sum") / pl.col("pre_n_ops")).alias("pre_amt_mean"))
           .drop("amt_sum"))
    pre.write_parquet(f"{OUT}/pretrain_agg.parquet")
    print("pretrain: клиентов с историей:", pre.height)


if __name__ == "__main__":
    main()