#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中古品価格予測システム - スケルトンコード（完成版）

機能：
1) CSVから査定データ（媒体、ランク、価格）を読み込む
2) 外れ値を除去する（IQR法）
3) データが少ないランクには、ランク間価格比率を使ってダミーデータを生成
4) Isotonic Regressionで単調回帰モデルを学習
5) 全ランク（S, SA, A, AB, B, BC, C）の価格を予測
6) submission.csv を埋めて出力
"""

import os
import glob
import pandas as pd
import numpy as np
from sklearn.isotonic import IsotonicRegression
from typing import Dict

# ランク順序の定義
RANK_ORDER = ["S", "SA", "A", "AB", "B", "BC", "C"]
RANK_TO_X = {r: i for i, r in enumerate(RANK_ORDER)}

# ランク間の価格比率（Sランクを1.0とした場合）
RANK_PRICE_RATIOS: Dict[str, float] = {
    "S": 1.00, "SA": 0.95, "A": 0.90, "AB": 0.85,
    "B": 0.80, "BC": 0.65, "C": 0.50
}

# paths (you said Data/ is used)
DATA_DIR = "Data"
EXPORT_DIR = os.path.join(DATA_DIR, "processed_exports")

SUBMISSION_DIR = os.path.join(DATA_DIR, "submissions")
SUBMISSION_PATH = os.path.join(SUBMISSION_DIR, "submission.csv")
OUT_PATH = os.path.join(SUBMISSION_DIR, "submission_filled.csv")



def load_data(csv_path: str) -> pd.DataFrame:
    """
    CSVファイルからデータを読み込む
    - CSVを読み込み
    - 'site', 'rank', 'price'列が存在することを確認
    - 型を整える / 欠損・異常値を除く
    """
    df = pd.read_csv(csv_path)

    required = {"site", "rank", "price"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns in {csv_path}. Required={required}, got={set(df.columns)}")

    df = df.copy()
    df["site"] = df["site"].astype(str)
    df["rank"] = df["rank"].astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df = df.dropna(subset=["site", "rank", "price"])
    df = df[df["rank"].isin(RANK_ORDER)]
    df = df[df["price"] > 0]

    return df.reset_index(drop=True)


def remove_outliers_iqr(df: pd.DataFrame, col: str = "price", group_col: str = "rank") -> pd.DataFrame:
    """
    IQR法で外れ値除去（rankごと）
    """
    keep_idx = []
    for r, g in df.groupby(group_col):
        if len(g) < 4:
            keep_idx.extend(g.index.tolist())
            continue
        q1 = g[col].quantile(0.25)
        q3 = g[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            keep_idx.extend(g.index.tolist())
            continue
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        keep_idx.extend(g[(g[col] >= lo) & (g[col] <= hi)].index.tolist())

    return df.loc[sorted(set(keep_idx))].reset_index(drop=True)


def generate_dummy_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    データが少ないランクのためにダミーデータを生成
    - 最もデータ数が多いランクを「基準ランク」として特定
    - 基準ランクの中央値（安定）を計算
    - RANK_PRICE_RATIOSを使って全ランクのダミーデータを生成
    - 実データには'is_dummy'=0、ダミーには'is_dummy'=1を付与
    """
    df = df.copy()
    df["is_dummy"] = 0

    # base rank = most frequent rank
    counts = df["rank"].value_counts()
    base_rank = counts.index[0]
    base_price = float(df.loc[df["rank"] == base_rank, "price"].median())

    # Convert base_rank price -> estimate S-level price, then generate all ranks
    base_s = base_price / RANK_PRICE_RATIOS[base_rank]

    present = set(df["rank"].unique())
    dummy_rows = []
    for r in RANK_ORDER:
        if r in present:
            continue
        p = base_s * RANK_PRICE_RATIOS[r]
        dummy_rows.append({"site": "dummy", "rank": r, "price": p, "is_dummy": 1})

    if dummy_rows:
        df = pd.concat([df, pd.DataFrame(dummy_rows)], ignore_index=True)

    return df


def train_model(df: pd.DataFrame) -> IsotonicRegression:
    """
    Isotonic Regressionで単調回帰モデルを学習
    - rankを数値化（S=0 ... C=6）
    - is_dummy の重みを下げる（ダミーの影響を弱く）
    """
    X = df["rank"].map(RANK_TO_X).astype(float).values
    y = df["price"].astype(float).values

    w = np.where(df["is_dummy"].values == 1, 0.2, 1.0).astype(float)

    model = IsotonicRegression(increasing=False, out_of_bounds="clip")
    model.fit(X, y, sample_weight=w)
    return model


def predict_all_ranks(model: IsotonicRegression) -> pd.DataFrame:
    """
    全ランクの価格を予測
    - RANK_ORDERの全ランクに対して予測を実行
    - DataFrameに変換（列: rank, predicted_price）
    """
    xs = np.array([RANK_TO_X[r] for r in RANK_ORDER], dtype=float)
    pred = model.predict(xs)

    pred = np.maximum(pred, 0)
    pred_int = np.round(pred).astype(int)

    return pd.DataFrame({"rank": RANK_ORDER, "predicted_price": pred_int})


def predict_product_price(product_csv: str, target_rank: str) -> int:
    """
    1商品について target_rank の価格を推論
    """
    df = load_data(product_csv)

    # Outlier removal per rank
    df = remove_outliers_iqr(df, col="price", group_col="rank")

    # Dummy data for missing ranks
    df = generate_dummy_data(df)

    # Train monotonic model
    model = train_model(df)

    # Predict and pick target rank
    preds = predict_all_ranks(model)
    row = preds[preds["rank"] == target_rank]
    if len(row) == 0:
        return int(np.round(float(preds["predicted_price"].median())))
    return int(row["predicted_price"].iloc[0])


def main():
    # 1) load submission template
    sub = pd.read_csv(SUBMISSION_PATH)
    if not {"product_id", "target_rank", "price"}.issubset(sub.columns):
        raise ValueError("submission.csv must have columns: product_id, target_rank, price")

    # 2) validate product files exist
    files = sorted(glob.glob(os.path.join(EXPORT_DIR, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {EXPORT_DIR}")

    # 3) fill prices
    prices = []
    for _, row in sub.iterrows():
        pid = str(row["product_id"]).strip()
        tr = str(row["target_rank"]).strip()

        product_path = os.path.join(EXPORT_DIR, f"{pid}.csv")
        if not os.path.exists(product_path):
            raise FileNotFoundError(f"Missing product file: {product_path}")

        pred_price = predict_product_price(product_path, tr)
        prices.append(pred_price)

    sub["price"] = prices

    # 4) output
    sub.to_csv(OUT_PATH, index=False)
    print("Saved:", OUT_PATH)
    print(sub.head(10))


if __name__ == "__main__":
    main()
