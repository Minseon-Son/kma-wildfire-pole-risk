# =========================================================
# MODEL B: Daily weather-conditioned pole risk prediction
# ---------------------------------------------------------
# 목적:
#   당일 raw weather + static + 과거 3년 fire feature
#   -> 해당 pole-date의 FFDRI >= 80 여부 예측
#
# 단위:
#   pole_id + date
#
# Split:
#   Train: 2017~2021 daily samples
#   Valid: 2022 daily samples
#   Test : 2023 daily samples
#
# 주의:
#   ffdri는 label 생성에만 사용.
#   weather_index, DWI, forest_index, terrain_index, daily_weight 등은 feature로 사용하지 않음.
# =========================================================

import os
import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import duckdb
import pyarrow.parquet as pq
import lightgbm as lgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# =========================================================
# 0. PATH
# =========================================================
BASE_DIR = Path("/Users/sonminseon/Downloads/deeplearning_project/04.modeling")

POLE_MERGED_PARQUET = BASE_DIR / "pole_merged.parquet"
POLE_FFDRI_PARQUET = BASE_DIR / "pole_ffdri.parquet"
WEATHER_CSV = BASE_DIR / "weather.csv"

# A에서 이미 만든 fire feature 재사용
A_OUT_DIR = BASE_DIR / "model_a_annual"
FIRE_FEATURE_DIR = A_OUT_DIR / "fire_features_by_year"
WEATHER_YEARLY_PARQUET = A_OUT_DIR / "weather_yearly_raw_features.parquet"

OUT_DIR = BASE_DIR / "model_b_daily_weather"
DATASET_DIR = OUT_DIR / "daily_datasets"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DATASET_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. 설정
# =========================================================
TRAIN_YEARS = [2017, 2018, 2019, 2020, 2021]
VALID_YEAR = 2022
TEST_YEAR = 2023

FFD_THRESHOLD = 80

# 산불 위험기간만 사용: 1~5월, 11~12월
USE_FIRE_SEASON_ONLY = True
FIRE_SEASON_MONTHS = [1, 2, 3, 4, 5, 11, 12]

# 데이터가 너무 커서 샘플링해서 학습
# train은 class별 cap
TRAIN_POS_CAP_PER_YEAR = 250_000
TRAIN_NEG_CAP_PER_YEAR = 250_000

# valid/test는 자연분포 유지하면서 cap
VALID_MAX_ROWS = 800_000
TEST_MAX_ROWS = 800_000

RANDOM_STATE = 42

USE_GRID_CD = False
ADD_PAST_WEATHER_YEARLY = True
ADD_3YR_FIRE_SUMMARY = True


# =========================================================
# 2. 유틸
# =========================================================
def safe_read_csv(path, **kwargs):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, **kwargs)


def downcast_numeric(df):
    for col in df.columns:
        if col in ["pole_id", "date"]:
            continue

        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(np.float32)

        elif pd.api.types.is_integer_dtype(df[col]):
            cmin = df[col].min()
            cmax = df[col].max()

            if pd.isna(cmin) or pd.isna(cmax):
                continue

            if cmin >= -128 and cmax <= 127:
                df[col] = df[col].astype(np.int8)
            elif cmin >= -32768 and cmax <= 32767:
                df[col] = df[col].astype(np.int16)
            elif cmin >= -2147483648 and cmax <= 2147483647:
                df[col] = df[col].astype(np.int32)

    return df


def check_inputs():
    print("\n▶ 입력 파일 확인")

    paths = [
        POLE_MERGED_PARQUET,
        POLE_FFDRI_PARQUET,
        WEATHER_CSV,
        FIRE_FEATURE_DIR,
    ]

    for p in paths:
        print(("✅" if Path(p).exists() else "❌"), p)

    for y in range(2014, 2023):
        p = FIRE_FEATURE_DIR / f"fire_features_{y}.parquet"
        print(("✅" if p.exists() else "❌"), p)

    if ADD_PAST_WEATHER_YEARLY:
        print(("✅" if WEATHER_YEARLY_PARQUET.exists() else "❌"), WEATHER_YEARLY_PARQUET)


# =========================================================
# 3. static pole feature
# =========================================================
def read_static_poles():
    schema = pq.read_schema(str(POLE_MERGED_PARQUET))
    available_cols = set(schema.names)

    static_cols = [
        "pole_id",
        "lon",
        "lat",
        "SIGUNGU_CD",
        "ADM_CD",
        "elevation_1",
        "slope_1",
        "aspect_1",
        "roughness_1",
        "tpi_1",
        "tri_1",
        "station_id",
        "station_distance_km",
        "nearest_fire_station_distance_km",
        "fire_station_count_10km",
        "fire_station_count_20km",
    ]

    if USE_GRID_CD:
        static_cols.append("GRID_CD")

    usecols = [c for c in static_cols if c in available_cols]

    df = pd.read_parquet(str(POLE_MERGED_PARQUET), columns=usecols)
    df["pole_id"] = df["pole_id"].astype(str)

    if "station_id" in df.columns:
        df["station_id"] = pd.to_numeric(df["station_id"], errors="coerce")

    df = downcast_numeric(df)
    return df


# =========================================================
# 4. daily raw weather
# =========================================================
def read_daily_weather():
    print("▶ daily weather 로드")

    w = safe_read_csv(WEATHER_CSV)
    w["date"] = pd.to_datetime(w["date"], errors="coerce")
    w = w.dropna(subset=["date"])

    w["stn_id"] = pd.to_numeric(w["stn_id"], errors="coerce")
    w = w.dropna(subset=["stn_id"])
    w["stn_id"] = w["stn_id"].astype(int)

    raw_cols = [
        "HM_AVG",
        "HM_MIN",
        "TA_AVG",
        "TA_MAX",
        "RN_DAY",
        "WS_AVG",
        "SS_DAY",
    ]

    for col in raw_cols:
        if col not in w.columns:
            w[col] = np.nan
        w[col] = pd.to_numeric(w[col], errors="coerce")

    use_cols = ["stn_id", "date"] + raw_cols
    w = w[use_cols].copy()

    rename_dict = {c: f"today_{c}" for c in raw_cols}
    w = w.rename(columns=rename_dict)

    w["today_no_rain"] = (w["today_RN_DAY"].fillna(0) <= 0).astype(np.int8)
    w["today_rain"] = (w["today_RN_DAY"].fillna(0) > 0).astype(np.int8)
    w["today_low_humidity"] = (w["today_HM_MIN"] <= 30).astype(np.int8)
    w["today_very_low_humidity"] = (w["today_HM_MIN"] <= 20).astype(np.int8)
    w["today_windy"] = (w["today_WS_AVG"] >= 4).astype(np.int8)
    w["today_hot"] = (w["today_TA_MAX"] >= 30).astype(np.int8)

    w = (
        w.groupby(["stn_id", "date"], as_index=False)
        .first()
    )

    w = downcast_numeric(w)

    print(f"   daily weather rows={len(w):,}")
    return w


# =========================================================
# 5. daily label sampling from pole_ffdri
# =========================================================
def get_label_counts_for_year(year):
    month_filter = ""
    if USE_FIRE_SEASON_ONLY:
        months = ",".join(map(str, FIRE_SEASON_MONTHS))
        month_filter = f"AND EXTRACT(month FROM CAST(date AS DATE)) IN ({months})"

    con = duckdb.connect()

    query = f"""
    WITH base AS (
        SELECT
            CAST(CASE WHEN ffdri >= {FFD_THRESHOLD} THEN 1 ELSE 0 END AS TINYINT) AS y
        FROM read_parquet('{str(POLE_FFDRI_PARQUET)}')
        WHERE EXTRACT(year FROM CAST(date AS DATE)) = {year}
        {month_filter}
    )
    SELECT y, COUNT(*) AS n
    FROM base
    GROUP BY y
    ORDER BY y
    """

    counts = con.execute(query).df()
    con.close()

    out = {0: 0, 1: 0}
    for _, row in counts.iterrows():
        out[int(row["y"])] = int(row["n"])

    return out


def sample_daily_labels_for_year(year, mode):
    """
    mode:
      - train: class별 cap
      - valid/test: 자연분포 유지 random sample
    """
    out_path = DATASET_DIR / f"daily_labels_{year}_{mode}.parquet"

    if out_path.exists():
        print(f"✅ label sample 이미 존재: {out_path}")
        return pd.read_parquet(str(out_path))

    print(f"\n▶ {year} daily label sample 생성 중 | mode={mode}")

    counts = get_label_counts_for_year(year)
    n0, n1 = counts[0], counts[1]
    ntotal = n0 + n1

    print(f"   raw label counts: 0={n0:,}, 1={n1:,}, total={ntotal:,}")

    month_filter = ""
    if USE_FIRE_SEASON_ONLY:
        months = ",".join(map(str, FIRE_SEASON_MONTHS))
        month_filter = f"AND EXTRACT(month FROM CAST(date AS DATE)) IN ({months})"

    base_sql = f"""
        SELECT
            CAST(pole_id AS VARCHAR) AS pole_id,
            CAST(date AS DATE) AS date,
            CAST(stn_id AS INTEGER) AS stn_id,
            CAST(EXTRACT(year FROM CAST(date AS DATE)) AS INTEGER) AS target_year,
            CAST(EXTRACT(month FROM CAST(date AS DATE)) AS INTEGER) AS month,
            CAST(EXTRACT(doy FROM CAST(date AS DATE)) AS INTEGER) AS dayofyear,
            CAST(ffdri AS FLOAT) AS target_ffdri,
            CAST(CASE WHEN ffdri >= {FFD_THRESHOLD} THEN 1 ELSE 0 END AS TINYINT) AS y_highrisk_80
        FROM read_parquet('{str(POLE_FFDRI_PARQUET)}')
        WHERE EXTRACT(year FROM CAST(date AS DATE)) = {year}
        {month_filter}
    """

    if mode == "train":
        pos_frac = min(1.0, TRAIN_POS_CAP_PER_YEAR / max(n1, 1))
        neg_frac = min(1.0, TRAIN_NEG_CAP_PER_YEAR / max(n0, 1))

        where_sample = f"""
        WHERE
            (y_highrisk_80 = 1 AND random() < {pos_frac})
            OR
            (y_highrisk_80 = 0 AND random() < {neg_frac})
        """

        print(f"   train sample frac: pos={pos_frac:.5f}, neg={neg_frac:.5f}")

    else:
        cap = VALID_MAX_ROWS if mode == "valid" else TEST_MAX_ROWS
        frac = min(1.0, cap / max(ntotal, 1))

        where_sample = f"WHERE random() < {frac}"
        print(f"   {mode} natural sample frac={frac:.5f}")

    query = f"""
    SELECT *
    FROM ({base_sql})
    {where_sample}
    """

    con = duckdb.connect()
    df = con.execute(query).df()
    con.close()

    df["pole_id"] = df["pole_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])

    df = downcast_numeric(df)
    df.to_parquet(str(out_path), index=False)

    print(
        f"✅ 저장: {out_path} | rows={len(df):,} | "
        f"pos_rate={df['y_highrisk_80'].mean():.4f}"
    )

    return df


# =========================================================
# 6. fire lag features
# =========================================================
def add_3yr_summaries(df):
    lag1_cols = [c for c in df.columns if c.endswith("_lag1")]

    for c1 in lag1_cols:
        base = c1[:-5]
        cols = [f"{base}_lag{i}" for i in [1, 2, 3]]

        if not all(c in df.columns for c in cols):
            continue

        if not all(pd.api.types.is_numeric_dtype(df[c]) for c in cols):
            continue

        if any(k in base for k in ["count", "sum", "days"]):
            df[f"{base}_3yr_sum"] = df[cols].sum(axis=1)
        elif base.endswith("_max"):
            df[f"{base}_3yr_max"] = df[cols].max(axis=1)
        elif base.endswith("_min"):
            df[f"{base}_3yr_min"] = df[cols].min(axis=1)
        else:
            df[f"{base}_3yr_mean"] = df[cols].mean(axis=1)

    return df


def merge_fire_lags(df, target_year):
    for lag in [1, 2, 3]:
        src_year = target_year - lag
        fire_path = FIRE_FEATURE_DIR / f"fire_features_{src_year}.parquet"

        if not fire_path.exists():
            raise FileNotFoundError(f"fire feature 없음: {fire_path}")

        fire_df = pd.read_parquet(str(fire_path))
        fire_df["pole_id"] = fire_df["pole_id"].astype(str)

        rename_dict = {
            c: f"{c}_lag{lag}"
            for c in fire_df.columns
            if c != "pole_id"
        }

        fire_df = fire_df.rename(columns=rename_dict)
        df = pd.merge(df, fire_df, on="pole_id", how="left")

        del fire_df
        gc.collect()

    if ADD_3YR_FIRE_SUMMARY:
        df = add_3yr_summaries(df)

    zero_fill_keywords = ["count", "sum", "days", "nearest_cause"]

    for col in df.columns:
        if any(k in col for k in zero_fill_keywords):
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(0)

    return df


# =========================================================
# 7. past yearly weather lag features
# =========================================================
def merge_past_weather_yearly(df, target_year):
    if not ADD_PAST_WEATHER_YEARLY:
        return df

    if not WEATHER_YEARLY_PARQUET.exists():
        print("⚠️ weather yearly feature 없음. past yearly weather는 생략.")
        return df

    weather_yearly = pd.read_parquet(str(WEATHER_YEARLY_PARQUET))

    for lag in [1, 2, 3]:
        src_year = target_year - lag

        wx = weather_yearly[weather_yearly["year"] == src_year].copy()
        wx = wx.drop(columns=["year"])

        rename_dict = {
            c: f"{c}_lag{lag}"
            for c in wx.columns
            if c != "stn_id"
        }

        wx = wx.rename(columns=rename_dict)

        df = pd.merge(
            df,
            wx,
            on="stn_id",
            how="left",
        )

        del wx
        gc.collect()

    del weather_yearly
    gc.collect()

    return df


# =========================================================
# 8. dataset 생성
# =========================================================
def make_daily_dataset_for_year(year, mode, static_df, weather_daily):
    out_path = DATASET_DIR / f"daily_dataset_{year}_{mode}.parquet"

    if out_path.exists():
        print(f"✅ daily dataset 이미 존재: {out_path}")
        return

    labels = sample_daily_labels_for_year(year, mode)

    print(f"▶ {year} {mode} dataset merge 시작")

    df = pd.merge(labels, weather_daily, on=["stn_id", "date"], how="left")
    del labels
    gc.collect()

    df = pd.merge(df, static_df, on="pole_id", how="left")

    # date feature
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12).astype(np.float32)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12).astype(np.float32)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 366).astype(np.float32)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 366).astype(np.float32)

    # 과거 3년 fire feature
    df = merge_fire_lags(df, target_year=year)

    # 과거 3년 weather yearly summary
    df = merge_past_weather_yearly(df, target_year=year)

    df = downcast_numeric(df)
    df.to_parquet(str(out_path), index=False)

    print(
        f"✅ 저장 완료: {out_path} | rows={len(df):,}, "
        f"cols={len(df.columns):,}, pos_rate={df['y_highrisk_80'].mean():.4f}"
    )

    del df
    gc.collect()


def make_all_daily_datasets():
    static_df = read_static_poles()
    weather_daily = read_daily_weather()

    for y in TRAIN_YEARS:
        make_daily_dataset_for_year(y, "train", static_df, weather_daily)

    make_daily_dataset_for_year(VALID_YEAR, "valid", static_df, weather_daily)
    make_daily_dataset_for_year(TEST_YEAR, "test", static_df, weather_daily)

    del static_df, weather_daily
    gc.collect()


# =========================================================
# 9. 학습/평가
# =========================================================
def load_dataset(years, mode):
    dfs = []

    for y in years:
        path = DATASET_DIR / f"daily_dataset_{y}_{mode}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(str(path))
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    return out


def encode_and_prepare_xy(train_df, valid_df, test_df):
    target_col = "y_highrisk_80"

    drop_cols = [
        "pole_id",
        "date",
        "target_year",
        "target_ffdri",
        target_col,
    ]

    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    cat_cols = [
        c for c in feature_cols
        if train_df[c].dtype == "object" or str(train_df[c].dtype).startswith("category")
    ]

    for col in cat_cols:
        values = train_df[col].fillna("__MISSING__").astype(str).unique()
        mapping = {v: i for i, v in enumerate(values)}

        train_df[col] = train_df[col].fillna("__MISSING__").astype(str).map(mapping).fillna(-1)
        valid_df[col] = valid_df[col].fillna("__MISSING__").astype(str).map(mapping).fillna(-1)
        test_df[col] = test_df[col].fillna("__MISSING__").astype(str).map(mapping).fillna(-1)

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).copy()

    X_valid = valid_df[feature_cols].copy()
    y_valid = valid_df[target_col].astype(int).copy()

    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int).copy()

    medians = X_train.median(numeric_only=True)

    X_train = X_train.fillna(medians).fillna(0)
    X_valid = X_valid.fillna(medians).fillna(0)
    X_test = X_test.fillna(medians).fillna(0)

    for c in X_train.columns:
        X_train[c] = pd.to_numeric(X_train[c], errors="coerce").fillna(0).astype(np.float32)
        X_valid[c] = pd.to_numeric(X_valid[c], errors="coerce").fillna(0).astype(np.float32)
        X_test[c] = pd.to_numeric(X_test[c], errors="coerce").fillna(0).astype(np.float32)

    return X_train, y_train, X_valid, y_valid, X_test, y_test, feature_cols, cat_cols


def find_best_threshold_balanced(y_true, proba):
    thresholds = np.quantile(proba, np.linspace(0.01, 0.99, 300))
    thresholds = np.unique(thresholds)

    best_t = 0.5
    best_score = -1

    y_true = np.asarray(y_true).astype(int)

    for t in thresholds:
        pred = (proba >= t).astype(int)

        tp = ((pred == 1) & (y_true == 1)).sum()
        tn = ((pred == 0) & (y_true == 0)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()

        tpr = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        balanced_acc = (tpr + tnr) / 2

        if balanced_acc > best_score:
            best_score = balanced_acc
            best_t = t

    return float(best_t)


def evaluate_binary(y_true, proba, threshold, name):
    pred = (proba >= threshold).astype(int)

    roc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    pr = average_precision_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan

    prec = precision_score(y_true, pred, zero_division=0)
    rec = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)

    cm = confusion_matrix(y_true, pred)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / max(tn + fp, 1)
        balanced_acc = (rec + specificity) / 2
    else:
        tn = fp = fn = tp = np.nan
        specificity = np.nan
        balanced_acc = np.nan

    print(f"\n===== {name} 평가 =====")
    print(f"threshold     : {threshold:.4f}")
    print(f"ROC-AUC       : {roc:.4f}")
    print(f"PR-AUC        : {pr:.4f}")
    print(f"Precision     : {prec:.4f}")
    print(f"Recall        : {rec:.4f}")
    print(f"Specificity   : {specificity:.4f}")
    print(f"Balanced Acc  : {balanced_acc:.4f}")
    print(f"F1            : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(classification_report(y_true, pred, zero_division=0))

    return {
        "dataset": name,
        "threshold": threshold,
        "roc_auc": roc,
        "pr_auc": pr,
        "precision": prec,
        "recall": rec,
        "specificity": specificity,
        "balanced_acc": balanced_acc,
        "f1": f1,
        "tn": int(tn) if not pd.isna(tn) else np.nan,
        "fp": int(fp) if not pd.isna(fp) else np.nan,
        "fn": int(fn) if not pd.isna(fn) else np.nan,
        "tp": int(tp) if not pd.isna(tp) else np.nan,
    }


def train_model():
    print("\n▶ B daily model 데이터 로드")

    train_df = load_dataset(TRAIN_YEARS, "train")
    valid_df = load_dataset([VALID_YEAR], "valid")
    test_df = load_dataset([TEST_YEAR], "test")

    print(f"Train rows={len(train_df):,}")
    print(f"Valid rows={len(valid_df):,}")
    print(f"Test rows ={len(test_df):,}")

    print("\nLabel 분포")
    print("Train:")
    print(train_df["y_highrisk_80"].value_counts(dropna=False))
    print("Valid:")
    print(valid_df["y_highrisk_80"].value_counts(dropna=False))
    print("Test:")
    print(test_df["y_highrisk_80"].value_counts(dropna=False))

    (
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
        feature_cols,
        cat_cols,
    ) = encode_and_prepare_xy(train_df, valid_df, test_df)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1)

    print(f"\nFeature 개수: {len(feature_cols)}")
    print(f"Categorical columns: {cat_cols}")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}")

    model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=96,
        max_depth=-1,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=80,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )

    print("\n▶ LightGBM 학습 시작")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, first_metric_only=True),
            lgb.log_evaluation(period=50),
        ],
    )

    valid_proba = model.predict_proba(X_valid)[:, 1]
    best_th = find_best_threshold_balanced(y_valid, valid_proba)

    test_proba = model.predict_proba(X_test)[:, 1]

    valid_result = evaluate_binary(y_valid, valid_proba, best_th, "VALID 2022")
    test_result = evaluate_binary(y_test, test_proba, best_th, "TEST 2023")

    result_df = pd.DataFrame([valid_result, test_result])
    metrics_path = OUT_DIR / "model_b_daily_metrics.csv"
    result_df.to_csv(str(metrics_path), index=False, encoding="utf-8-sig")

    pred_test = test_df[
        [
            "pole_id",
            "date",
            "target_year",
            "target_ffdri",
            "y_highrisk_80",
        ]
    ].copy()

    pred_test["pred_proba"] = test_proba.astype(np.float32)
    pred_test["pred_label"] = (test_proba >= best_th).astype(np.int8)

    pred_path = OUT_DIR / "model_b_daily_test_2023_predictions.parquet"
    pred_test.to_parquet(str(pred_path), index=False)

    fi = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_gain": model.booster_.feature_importance(importance_type="gain"),
            "importance_split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False)

    fi_path = OUT_DIR / "model_b_daily_feature_importance.csv"
    fi.to_csv(str(fi_path), index=False, encoding="utf-8-sig")

    model_path = OUT_DIR / "model_b_daily_lightgbm.txt"
    model.booster_.save_model(str(model_path))

    print("\n✅ 저장 완료")
    print(f"metrics           : {metrics_path}")
    print(f"test predictions  : {pred_path}")
    print(f"feature importance: {fi_path}")
    print(f"model             : {model_path}")


# =========================================================
# 10. main
# =========================================================
if __name__ == "__main__":
    print("=" * 80)
    print("MODEL B: Daily weather-conditioned FFDRI>=80 prediction")
    print("=" * 80)

    check_inputs()
    make_all_daily_datasets()
    train_model()

    print("\n🎉 B 모델 전체 완료")