"""
python -u ~/Downloads/deeplearning_project/00_raw/code/merge_features.py \
  --base /Users/sonminseon/Downloads/deeplearning_project/03_output/terrain_features.csv \
  --features /Users/sonminseon/Downloads/deeplearning_project/03_output/relative_elevation_500m.csv \
  --output ~/Downloads/deeplearning_project/03_output/pole_terrain_features_v2.csv
"""
import os
import argparse
import pandas as pd
from functools import reduce


def read_csv_safely(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949")


def clean_feature_df(df, key="pole_id"):
    if key not in df.columns:
        raise ValueError(f"'{key}' column not found. columns={list(df.columns)}")

    # QGIS export에서 자주 딸려오는 불필요 컬럼 제거
    drop_candidates = [
        "fid", "FID", "id", "ID",
        "geometry", "geom", "wkt", "WKT",
        "lon", "lat",
        "BASE_DATE", "BASE_DATE_2",
        "SIGUNGU_CD", "SIGUNGU_NM",
        "ADM_CD", "ADM_NM",
        "GRID_CD",
    ]

    keep_drop = [c for c in drop_candidates if c in df.columns and c != key]
    df = df.drop(columns=keep_drop)

    # pole_id 중복 체크
    if df[key].duplicated().any():
        dup_n = df[key].duplicated().sum()
        print(f"[WARN] duplicated {key}: {dup_n}. Keeping first row per {key}.")
        df = df.drop_duplicates(subset=[key], keep="first")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base CSV path, usually pole_terrain_features.csv or pole_meta.csv")
    parser.add_argument("--features", nargs="+", required=True, help="Feature CSV paths to merge")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--key", default="pole_id", help="Merge key column")
    parser.add_argument("--how", default="left", choices=["left", "inner", "outer"], help="Merge method")
    args = parser.parse_args()

    base = read_csv_safely(args.base)

    if args.key not in base.columns:
        raise ValueError(f"Base file does not have '{args.key}'. columns={list(base.columns)}")

    print(f"[BASE] {args.base}")
    print(f"       shape={base.shape}, unique {args.key}={base[args.key].nunique()}")

    merged = base.copy()

    for path in args.features:
        feat = read_csv_safely(path)
        feat = clean_feature_df(feat, key=args.key)

        print(f"[MERGE] {path}")
        print(f"        shape={feat.shape}, unique {args.key}={feat[args.key].nunique()}")
        print(f"        columns={list(feat.columns)}")

        before_rows = len(merged)
        merged = merged.merge(feat, on=args.key, how=args.how)

        if len(merged) != before_rows and args.how == "left":
            print(f"[WARN] row count changed: {before_rows} -> {len(merged)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    merged.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("[DONE]")
    print(f"output={args.output}")
    print(f"shape={merged.shape}")
    print(f"unique {args.key}={merged[args.key].nunique()}")

    na_summary = merged.isna().sum()
    na_summary = na_summary[na_summary > 0]
    if len(na_summary) > 0:
        print("[NA columns]")
        print(na_summary)


if __name__ == "__main__":
    main()