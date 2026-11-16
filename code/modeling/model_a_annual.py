# =========================================================
# MODEL A: Annual pole-level FFDRI>=80 prediction
# ---------------------------------------------------------
# 목적:
#   과거 3년의 static + raw weather + pole_fire ID lookup feature
#   -> target_year의 FFDRI >= 80 여부 예측
#
# Split:
#   Train: 2017~2021
#   Valid: 2022
#   Test : 2023
#
# Feature window:
#   target_year=2023이면 2020, 2021, 2022만 feature로 사용
#
# 주의:
#   pole_ffdri.parquet의 ffdri는 label 생성에만 사용.
#   ffdri, weather_index, DWI, forest_index, terrain_index, daily_weight 등은 feature로 사용하지 않음.
# =========================================================

import os
import re
import gc
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

import lightgbm as lgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# =========================================================
# 0. PATH 설정
# =========================================================
BASE_DIR = Path("/Users/sonminseon/Downloads/deeplearning_project/04.modeling")

POLE_MERGED_PARQUET = BASE_DIR / "pole_merged.parquet"
POLE_FFDRI_PARQUET = BASE_DIR / "pole_ffdri.parquet"

WEATHER_CSV = BASE_DIR / "weather.csv"
FIRE_HISTORY_CSV = BASE_DIR / "fire_history.csv"

# /Users/sonminseon/Downloads/deeplearning_project/04.modeling/pole_fire_yearly/pole_fire_2016.csv
POLE_FIRE_DIR = BASE_DIR / "pole_fire_yearly"

OUT_DIR = BASE_DIR / "model_a_annual"

LABEL_PARQUET = OUT_DIR / "label_yearly_ffdri80.parquet"
WEATHER_YEARLY_PARQUET = OUT_DIR / "weather_yearly_raw_features.parquet"
FIRE_FEATURE_DIR = OUT_DIR / "fire_features_by_year"
ANNUAL_DATASET_DIR = OUT_DIR / "annual_datasets"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIRE_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
ANNUAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. 설정
# =========================================================
YEARS = list(range(2014, 2024))
TARGET_YEARS = list(range(2017, 2024))

TRAIN_YEARS = [2017, 2018, 2019, 2020, 2021]
VALID_YEAR = 2022
TEST_YEAR = 2023

FFD_THRESHOLD = 80

# pole_fire csv를 chunk 단위로 읽음
CHUNK_SIZE = 100_000

# 처음 전체 학습이 메모리 터지면 2_000_000 정도로 바꿔서 테스트
# 전체 학습하려면 None
MAX_TRAIN_ROWS = None

RANDOM_STATE = 42

# GRID_CD는 고유값이 너무 많을 수 있어서 일단 False 추천
USE_GRID_CD = False


# =========================================================
# 2. 파일 존재 확인
# =========================================================
def check_input_files():
    print("\n▶ 입력 파일 확인")

    required = [
        POLE_MERGED_PARQUET,
        POLE_FFDRI_PARQUET,
        WEATHER_CSV,
        FIRE_HISTORY_CSV,
        POLE_FIRE_DIR,
    ]

    for p in required:
        if Path(p).exists():
            print(f"✅ {p}")
        else:
            print(f"❌ 없음: {p}")

    for y in range(2014, 2023):
        try:
            f = find_pole_fire_file(y)
            print(f"✅ pole_fire {y}: {f}")
        except Exception as e:
            print(f"❌ pole_fire {y}: {e}")

    print()


# =========================================================
# 3. 공통 유틸
# =========================================================
def safe_read_csv(path, **kwargs):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue

    return pd.read_csv(path, **kwargs)


def normalize_id(x):
    if pd.isna(x):
        return ""

    s = str(x).strip()

    if s.lower() in ["", "nan", "none", "null", "[]", "{}"]:
        return ""

    return s


def safe_col_name(x):
    x = str(x).strip()
    x = re.sub(r"[^0-9A-Za-z가-힣_]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")

    if x == "":
        x = "unknown"

    return x


def parse_fire_ids_cell(x):
    """
    fire_ids_1km_by_ym 같은 셀을 fire_id 리스트로 변환.

    방어하는 형태:
      - "F001,F002"
      - "2016-03:F001,F002;2016-04:F003"
      - "['F001', 'F002']"
      - NaN, 빈 문자열
    """
    if pd.isna(x):
        return []

    s = str(x).strip()

    if s.lower() in ["", "nan", "none", "null", "[]", "{}"]:
        return []

    # "2016-03:" 같은 ym key 제거
    s = re.sub(r"\d{4}[-./]\d{2}\s*[:=]", ",", s)

    for ch in ["[", "]", "{", "}", "(", ")", "'", '"']:
        s = s.replace(ch, ",")

    s = s.replace("|", ",").replace(";", ",")

    parts = re.split(r"[,\s]+", s)

    out = []

    for p in parts:
        p = p.strip().strip(":").strip()

        if p.lower() in ["", "nan", "none", "null"]:
            continue

        if re.fullmatch(r"\d{4}[-./]\d{2}", p):
            continue

        out.append(p)

    # 중복 제거, 순서 유지
    return list(dict.fromkeys(out))


def downcast_df(df):
    for col in df.columns:
        if col in ["pole_id"]:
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

def force_feature_dtypes(df):
    """
    Parquet chunk 저장 시 schema mismatch 방지용.
    pole_id 제외 모든 feature를 float32로 통일.
    LightGBM은 float feature를 그대로 잘 받으므로 문제 없음.
    """
    df["pole_id"] = df["pole_id"].astype(str)

    for col in df.columns:
        if col == "pole_id":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    return df

def find_pole_fire_file(year):
    """
    우선순위:
      1. pole_fire_2016.csv
      2. pole_fire_id_2016.csv
      3. *2016*.csv
    """
    patterns = [
        POLE_FIRE_DIR / f"pole_fire_{year}.csv",
        POLE_FIRE_DIR / f"pole_fire_id_{year}.csv",
        POLE_FIRE_DIR / f"*{year}*.csv",
    ]

    candidates = []

    for p in patterns:
        candidates.extend(glob.glob(str(p)))

    candidates = sorted(list(set(candidates)))

    if not candidates:
        raise FileNotFoundError(
            f"{year}년 pole_fire csv를 찾지 못했습니다. 폴더: {POLE_FIRE_DIR}"
        )

    return candidates[0]


# =========================================================
# 4. Label 생성: pole_ffdri.parquet -> pole_id, target_year, y
# =========================================================
def make_yearly_labels():
    if LABEL_PARQUET.exists():
        print(f"✅ label 이미 존재: {LABEL_PARQUET}")
        return

    print("▶ label 생성 중: target_year별 FFDRI >= 80 여부")

    con = duckdb.connect()

    query = f"""
    COPY (
        SELECT
            CAST(pole_id AS VARCHAR) AS pole_id,
            CAST(EXTRACT(year FROM CAST(date AS DATE)) AS INTEGER) AS target_year,
            CAST(MAX(ffdri) AS FLOAT) AS target_max_ffdri,
            CAST(SUM(CASE WHEN ffdri >= {FFD_THRESHOLD} THEN 1 ELSE 0 END) AS INTEGER) AS target_highrisk_days,
            CAST(CASE WHEN MAX(ffdri) >= {FFD_THRESHOLD} THEN 1 ELSE 0 END AS TINYINT) AS y_highrisk_80
        FROM read_parquet('{str(POLE_FFDRI_PARQUET)}')
        WHERE EXTRACT(year FROM CAST(date AS DATE)) BETWEEN {min(TARGET_YEARS)} AND {max(TARGET_YEARS)}
        GROUP BY 1, 2
    )
    TO '{str(LABEL_PARQUET)}'
    (FORMAT PARQUET);
    """

    con.execute(query)
    con.close()

    print(f"✅ label 저장 완료: {LABEL_PARQUET}")


# =========================================================
# 5. Weather 연도별 raw feature 생성
# =========================================================
def make_weather_yearly_features():
    if WEATHER_YEARLY_PARQUET.exists():
        print(f"✅ weather yearly feature 이미 존재: {WEATHER_YEARLY_PARQUET}")
        return

    print("▶ weather yearly raw feature 생성 중")

    w = safe_read_csv(WEATHER_CSV)
    w["date"] = pd.to_datetime(w["date"], errors="coerce")
    w = w.dropna(subset=["date"])

    w["year"] = w["date"].dt.year.astype(int)
    w["month"] = w["date"].dt.month.astype(int)
    w["stn_id"] = pd.to_numeric(w["stn_id"], errors="coerce").astype("Int64")
    w = w.dropna(subset=["stn_id"])
    w["stn_id"] = w["stn_id"].astype(int)

    # FFDRI/DWI 계열 사용 X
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

    w["dry_day"] = (w["RN_DAY"].fillna(0) <= 0).astype(np.int8)
    w["rain_day"] = (w["RN_DAY"].fillna(0) > 0).astype(np.int8)
    w["low_humidity_day"] = (w["HM_MIN"] <= 30).astype(np.int8)
    w["very_low_humidity_day"] = (w["HM_MIN"] <= 20).astype(np.int8)
    w["windy_day"] = (w["WS_AVG"] >= 4).astype(np.int8)
    w["hot_day"] = (w["TA_MAX"] >= 30).astype(np.int8)

    # 산불 위험기간: 1~5월, 11~12월
    w["fire_season"] = w["month"].isin([1, 2, 3, 4, 5, 11, 12]).astype(np.int8)

    def agg_weather(df, prefix):
        out = (
            df.groupby(["stn_id", "year"], as_index=False)
            .agg(
                **{
                    f"{prefix}_TA_AVG_mean": ("TA_AVG", "mean"),
                    f"{prefix}_TA_MAX_mean": ("TA_MAX", "mean"),
                    f"{prefix}_TA_MAX_max": ("TA_MAX", "max"),
                    f"{prefix}_HM_AVG_mean": ("HM_AVG", "mean"),
                    f"{prefix}_HM_MIN_mean": ("HM_MIN", "mean"),
                    f"{prefix}_HM_MIN_min": ("HM_MIN", "min"),
                    f"{prefix}_RN_DAY_sum": ("RN_DAY", "sum"),
                    f"{prefix}_RN_DAY_mean": ("RN_DAY", "mean"),
                    f"{prefix}_WS_AVG_mean": ("WS_AVG", "mean"),
                    f"{prefix}_WS_AVG_max": ("WS_AVG", "max"),
                    f"{prefix}_SS_DAY_sum": ("SS_DAY", "sum"),
                    f"{prefix}_SS_DAY_mean": ("SS_DAY", "mean"),
                    f"{prefix}_dry_days": ("dry_day", "sum"),
                    f"{prefix}_rain_days": ("rain_day", "sum"),
                    f"{prefix}_low_humidity_days": ("low_humidity_day", "sum"),
                    f"{prefix}_very_low_humidity_days": ("very_low_humidity_day", "sum"),
                    f"{prefix}_windy_days": ("windy_day", "sum"),
                    f"{prefix}_hot_days": ("hot_day", "sum"),
                }
            )
        )

        return out

    wx_all = agg_weather(w, "wx_all")
    wx_fs = agg_weather(w[w["fire_season"] == 1].copy(), "wx_fs")

    out = pd.merge(wx_all, wx_fs, on=["stn_id", "year"], how="left")
    out = downcast_df(out)

    out.to_parquet(str(WEATHER_YEARLY_PARQUET), index=False)

    print(f"✅ weather yearly feature 저장 완료: {WEATHER_YEARLY_PARQUET}")


# =========================================================
# 6. fire_history lookup 준비
# =========================================================
def prepare_fire_history_lookup():
    print("▶ fire_history lookup 준비 중")

    hist = safe_read_csv(FIRE_HISTORY_CSV)

    if "fire_id" not in hist.columns:
        raise ValueError("fire_history.csv에 fire_id 컬럼이 없습니다.")

    hist["fire_id"] = hist["fire_id"].map(normalize_id)
    hist = hist[hist["fire_id"] != ""].copy()

    if "date" in hist.columns:
        hist["date"] = pd.to_datetime(hist["date"], errors="coerce")
        hist["fire_month"] = hist["date"].dt.month
        hist["fire_year"] = hist["date"].dt.year
    else:
        hist["fire_month"] = np.nan
        hist["fire_year"] = np.nan

    if "cause" not in hist.columns:
        hist["cause"] = "unknown"

    hist["cause"] = hist["cause"].fillna("unknown").astype(str)

    numeric_candidates = [
        "damage_area",
        "suppression_personnel",
        "temp_c",
        "humidity_pct",
        "wind_speed_ms",
        "precip_mm",
        "elevation",
        "dist_to_nonforest",
        "dist_to_fire_station",
        "dist_to_trail",
        "tree_height",
    ]

    numeric_cols = [c for c in numeric_candidates if c in hist.columns]

    for col in numeric_cols:
        hist[col] = pd.to_numeric(hist[col], errors="coerce")

    # cause가 너무 많으면 feature가 과하게 늘어나므로 상위 15개만 사용
    cause_counts = hist["cause"].value_counts()
    causes = list(cause_counts.head(15).index)

    lookup = {
        "fire_id_set": set(hist["fire_id"]),
        "numeric_cols": numeric_cols,
        "causes": causes,
        "cause_safe": {c: safe_col_name(c) for c in causes},
        "cause_map": dict(zip(hist["fire_id"], hist["cause"])),
        "month_map": dict(zip(hist["fire_id"], hist["fire_month"])),
        "year_map": dict(zip(hist["fire_id"], hist["fire_year"])),
        "num_maps": {},
    }

    for col in numeric_cols:
        lookup["num_maps"][col] = dict(zip(hist["fire_id"], hist[col]))

    print(f"   fire_history rows: {len(hist):,}")
    print(f"   numeric cols: {numeric_cols}")
    print(f"   cause cols: {causes}")

    return lookup


def summarize_fire_ids(ids, lookup, prefix):
    """
    특정 pole 주변 fire_id 리스트를 fire_history에서 찾아 요약.
    """
    valid_ids = []

    for fid in ids:
        fid = normalize_id(fid)

        if fid and fid in lookup["fire_id_set"]:
            valid_ids.append(fid)

    valid_ids = list(dict.fromkeys(valid_ids))

    res = {}
    res[f"{prefix}_count"] = len(valid_ids)

    if len(valid_ids) == 0:
        for col in lookup["numeric_cols"]:
            res[f"{prefix}_{col}_sum"] = 0.0
            res[f"{prefix}_{col}_mean"] = np.nan

        res[f"{prefix}_fire_month_mean"] = np.nan

        for cause in lookup["causes"]:
            cause_safe = lookup["cause_safe"][cause]
            res[f"{prefix}_cause_{cause_safe}_count"] = 0

        return res

    for col in lookup["numeric_cols"]:
        vals = [lookup["num_maps"][col].get(fid, np.nan) for fid in valid_ids]
        arr = np.array(vals, dtype=float)

        if np.all(np.isnan(arr)):
            res[f"{prefix}_{col}_sum"] = 0.0
            res[f"{prefix}_{col}_mean"] = np.nan
        else:
            res[f"{prefix}_{col}_sum"] = float(np.nansum(arr))
            res[f"{prefix}_{col}_mean"] = float(np.nanmean(arr))

    months = [lookup["month_map"].get(fid, np.nan) for fid in valid_ids]
    months = np.array(months, dtype=float)
    res[f"{prefix}_fire_month_mean"] = (
        float(np.nanmean(months)) if not np.all(np.isnan(months)) else np.nan
    )

    causes_for_ids = [lookup["cause_map"].get(fid, "unknown") for fid in valid_ids]

    for cause in lookup["causes"]:
        cause_safe = lookup["cause_safe"][cause]
        res[f"{prefix}_cause_{cause_safe}_count"] = int(
            sum(c == cause for c in causes_for_ids)
        )

    return res


# =========================================================
# 7. pole_fire_연도.csv -> 연도별 fire feature 생성
# =========================================================
def build_fire_features_for_chunk(chunk, lookup):
    chunk["pole_id"] = chunk["pole_id"].astype(str)

    out = pd.DataFrame()
    out["pole_id"] = chunk["pole_id"].values

    # -------------------------
    # nearest_fire_id feature
    # -------------------------
    nearest_id_col = None
    for c in ["nearest_fire_id", "nearest_fire_ID", "nearest_id"]:
        if c in chunk.columns:
            nearest_id_col = c
            break

    nearest_km_col = None
    for c in ["nearest_fire_km", "nearest_fire_distance_km", "nearest_km"]:
        if c in chunk.columns:
            nearest_km_col = c
            break

    if nearest_km_col is not None:
        out["nearest_fire_km"] = pd.to_numeric(
            chunk[nearest_km_col],
            errors="coerce"
        ).astype(np.float32)
    else:
        out["nearest_fire_km"] = np.nan

    if nearest_id_col is not None:
        nearest_ids = chunk[nearest_id_col].map(normalize_id)

        for col in lookup["numeric_cols"]:
            out[f"nearest_{col}"] = nearest_ids.map(
                lookup["num_maps"][col]
            ).astype(np.float32)

        out["nearest_fire_month"] = nearest_ids.map(
            lookup["month_map"]
        ).astype(np.float32)

        nearest_cause = nearest_ids.map(lookup["cause_map"]).fillna("unknown")

        for cause in lookup["causes"]:
            cause_safe = lookup["cause_safe"][cause]
            out[f"nearest_cause_{cause_safe}"] = (
                nearest_cause == cause
            ).astype(np.int8)

    else:
        for col in lookup["numeric_cols"]:
            out[f"nearest_{col}"] = np.nan

        out["nearest_fire_month"] = np.nan

        for cause in lookup["causes"]:
            cause_safe = lookup["cause_safe"][cause]
            out[f"nearest_cause_{cause_safe}"] = 0

    # -------------------------
    # 반경별 fire_ids feature
    # -------------------------
    radius_cols = {
        "1km": ["fire_ids_1km_by_ym", "fire_ids_1km"],
        "3km": ["fire_ids_3km_by_ym", "fire_ids_3km"],
        "5km": ["fire_ids_5km_by_ym", "fire_ids_5km"],
    }

    for radius, candidates in radius_cols.items():
        col_name = None

        for c in candidates:
            if c in chunk.columns:
                col_name = c
                break

        prefix = f"r{radius}"

        if col_name is None:
            summaries = [
                summarize_fire_ids([], lookup, prefix)
                for _ in range(len(chunk))
            ]
        else:
            parsed = chunk[col_name].map(parse_fire_ids_cell)
            summaries = [
                summarize_fire_ids(ids, lookup, prefix)
                for ids in parsed
            ]

        summary_df = pd.DataFrame(summaries)

        out = pd.concat(
            [out.reset_index(drop=True), summary_df.reset_index(drop=True)],
            axis=1,
        )

    out = downcast_df(out)

    return out


def make_fire_features_for_year(year, lookup):
    out_path = FIRE_FEATURE_DIR / f"fire_features_{year}.parquet"

    if out_path.exists():
        print(f"✅ {year} fire feature 이미 존재: {out_path}")
        return

    csv_path = find_pole_fire_file(year)
    print(f"▶ {year} fire feature 생성 중: {csv_path}")

    needed_cols = {
        "pole_id",
        "nearest_fire_id",
        "nearest_fire_ID",
        "nearest_id",
        "nearest_fire_km",
        "nearest_fire_distance_km",
        "nearest_km",
        "fire_ids_1km_by_ym",
        "fire_ids_3km_by_ym",
        "fire_ids_5km_by_ym",
        "fire_ids_1km",
        "fire_ids_3km",
        "fire_ids_5km",
    }

    if out_path.exists():
        out_path.unlink()

    writer = None
    success = False

    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            reader = pd.read_csv(
                csv_path,
                encoding=enc,
                usecols=lambda c: c in needed_cols,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            )

            for idx, chunk in enumerate(reader, start=1):
                if "pole_id" not in chunk.columns:
                    raise ValueError(f"{csv_path}에 pole_id 컬럼이 없습니다.")

                feat = build_fire_features_for_chunk(chunk, lookup)
                feat = force_feature_dtypes(feat)
                table = pa.Table.from_pandas(feat, preserve_index=False)

                if writer is None:
                    writer = pq.ParquetWriter(
                        str(out_path),
                        table.schema,
                        compression="snappy",
                    )

                writer.write_table(table)

                print(f"   chunk {idx} 저장 완료 | rows={len(feat):,}")

                del chunk, feat, table
                gc.collect()

            success = True
            break

        except UnicodeDecodeError:
            continue

    if writer is not None:
        writer.close()

    if not success:
        raise RuntimeError(f"{year} fire feature 생성 실패: {csv_path}")

    print(f"✅ {year} fire feature 저장 완료: {out_path}")


def make_all_fire_features():
    lookup = prepare_fire_history_lookup()

    # target 2017 -> 2014,2015,2016 필요
    # target 2023 -> 2020,2021,2022 필요
    needed_fire_years = list(range(2014, 2023))

    for y in needed_fire_years:
        make_fire_features_for_year(y, lookup)


# =========================================================
# 8. static pole feature 로드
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

    print(f"▶ static pole columns 사용: {usecols}")

    df = pd.read_parquet(str(POLE_MERGED_PARQUET), columns=usecols)
    df["pole_id"] = df["pole_id"].astype(str)

    if "station_id" not in df.columns:
        raise ValueError("pole_merged.parquet에 station_id 컬럼이 없습니다.")

    df["station_id"] = pd.to_numeric(df["station_id"], errors="coerce").astype("Int64")

    df = downcast_df(df)

    return df


# =========================================================
# 9. target_year별 annual dataset 생성
# =========================================================
def add_3yr_summaries(df):
    """
    lag1, lag2, lag3 컬럼이 모두 있으면 3yr 요약 생성.
    count/sum/days 계열은 sum,
    max 계열은 max,
    min 계열은 min,
    나머지는 mean.
    """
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


def make_annual_dataset_for_target_year(target_year):
    out_path = ANNUAL_DATASET_DIR / f"annual_dataset_target_{target_year}.parquet"

    if out_path.exists():
        print(f"✅ annual dataset 이미 존재: {out_path}")
        return

    print(f"\n▶ target_year={target_year} annual dataset 생성 중")

    static_df = read_static_poles()

    labels = pd.read_parquet(
        str(LABEL_PARQUET),
        filters=[("target_year", "=", target_year)],
    )

    labels["pole_id"] = labels["pole_id"].astype(str)

    df = pd.merge(static_df, labels, on="pole_id", how="inner")
    df["target_year"] = int(target_year)

    del static_df, labels
    gc.collect()

    # -------------------------
    # weather lag feature merge
    # -------------------------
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
            left_on="station_id",
            right_on="stn_id",
            how="left",
        )

        df = df.drop(columns=["stn_id"])

        del wx
        gc.collect()

    del weather_yearly
    gc.collect()

    # -------------------------
    # fire lag feature merge
    # -------------------------
    for lag in [1, 2, 3]:
        src_year = target_year - lag
        fire_path = FIRE_FEATURE_DIR / f"fire_features_{src_year}.parquet"

        if not fire_path.exists():
            raise FileNotFoundError(f"fire feature가 없습니다: {fire_path}")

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

    # lag 3년 요약 추가
    df = add_3yr_summaries(df)

    # fire count/cause/sum 계열 결측은 0으로
    zero_fill_keywords = ["count", "sum", "days", "nearest_cause"]

    for col in df.columns:
        if any(k in col for k in zero_fill_keywords):
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(0)

    df = downcast_df(df)
    df.to_parquet(str(out_path), index=False)

    print(
        f"✅ annual dataset 저장 완료: {out_path} | "
        f"rows={len(df):,}, cols={len(df.columns):,}"
    )

    del df
    gc.collect()


def make_all_annual_datasets():
    for y in TARGET_YEARS:
        make_annual_dataset_for_target_year(y)


# =========================================================
# 10. 모델 학습/평가
# =========================================================
def load_annual_dataset(years):
    dfs = []

    for y in years:
        path = ANNUAL_DATASET_DIR / f"annual_dataset_target_{y}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        tmp = pd.read_parquet(str(path))
        dfs.append(tmp)

    out = pd.concat(dfs, ignore_index=True)

    return out


def maybe_sample_train(df):
    if MAX_TRAIN_ROWS is None:
        return df

    if len(df) <= MAX_TRAIN_ROWS:
        return df

    print(f"⚠️ train rows가 커서 샘플링: {len(df):,} -> {MAX_TRAIN_ROWS:,}")

    pos = df[df["y_highrisk_80"] == 1]
    neg = df[df["y_highrisk_80"] == 0]

    remain = MAX_TRAIN_ROWS - len(pos)

    if remain <= 0:
        return pos.sample(MAX_TRAIN_ROWS, random_state=RANDOM_STATE)

    neg_sample = neg.sample(min(remain, len(neg)), random_state=RANDOM_STATE)

    out = pd.concat([pos, neg_sample], ignore_index=True)
    out = out.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    return out


def encode_categoricals(train_df, valid_df, test_df, feature_cols):
    cat_cols = []

    for col in feature_cols:
        if train_df[col].dtype == "object" or str(train_df[col].dtype).startswith("category"):
            cat_cols.append(col)

    encoders = {}

    for col in cat_cols:
        vals = train_df[col].fillna("__MISSING__").astype(str).unique()
        mapping = {v: i for i, v in enumerate(vals)}

        encoders[col] = mapping

        train_df[col] = (
            train_df[col]
            .fillna("__MISSING__")
            .astype(str)
            .map(mapping)
            .fillna(-1)
            .astype(np.int32)
        )

        valid_df[col] = (
            valid_df[col]
            .fillna("__MISSING__")
            .astype(str)
            .map(mapping)
            .fillna(-1)
            .astype(np.int32)
        )

        test_df[col] = (
            test_df[col]
            .fillna("__MISSING__")
            .astype(str)
            .map(mapping)
            .fillna(-1)
            .astype(np.int32)
        )

    return train_df, valid_df, test_df, cat_cols, encoders


def get_xy(train_df, valid_df, test_df):
    target_col = "y_highrisk_80"

    drop_cols = [
        "pole_id",
        "target_year",
        "target_max_ffdri",
        "target_highrisk_days",
        target_col,
    ]

    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    train_df, valid_df, test_df, cat_cols, encoders = encode_categoricals(
        train_df,
        valid_df,
        test_df,
        feature_cols,
    )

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

    return (
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
        feature_cols,
        cat_cols,
        medians,
    )


def find_best_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    if len(thresholds) == 0:
        return 0.5

    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )

    best_idx = int(np.nanargmax(f1))

    return float(thresholds[best_idx])


def evaluate_binary(y_true, proba, threshold, name):
    pred = (proba >= threshold).astype(int)

    roc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    pr = average_precision_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
    prec = precision_score(y_true, pred, zero_division=0)
    rec = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    cm = confusion_matrix(y_true, pred)

    print(f"\n===== {name} 평가 =====")
    print(f"threshold : {threshold:.4f}")
    print(f"ROC-AUC   : {roc:.4f}")
    print(f"PR-AUC    : {pr:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1        : {f1:.4f}")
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
        "f1": f1,
        "tn": int(cm[0, 0]) if cm.shape == (2, 2) else np.nan,
        "fp": int(cm[0, 1]) if cm.shape == (2, 2) else np.nan,
        "fn": int(cm[1, 0]) if cm.shape == (2, 2) else np.nan,
        "tp": int(cm[1, 1]) if cm.shape == (2, 2) else np.nan,
    }


def train_model():
    print("\n▶ annual model 학습 데이터 로드")

    train_df = load_annual_dataset(TRAIN_YEARS)
    valid_df = load_annual_dataset([VALID_YEAR])
    test_df = load_annual_dataset([TEST_YEAR])

    train_df = maybe_sample_train(train_df)

    print(f"Train target years: {TRAIN_YEARS} | rows={len(train_df):,}")
    print(f"Valid target year : {VALID_YEAR} | rows={len(valid_df):,}")
    print(f"Test target year  : {TEST_YEAR} | rows={len(test_df):,}")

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
        medians,
    ) = get_xy(train_df, valid_df, test_df)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1)

    print(f"\nFeature 개수: {len(feature_cols)}")
    print(f"Categorical columns: {cat_cols}")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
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
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(period=50),
        ],
    )

    valid_proba = model.predict_proba(X_valid)[:, 1]
    best_th = find_best_threshold(y_valid, valid_proba)

    test_proba = model.predict_proba(X_test)[:, 1]

    valid_result = evaluate_binary(y_valid, valid_proba, best_th, "VALID 2022")
    test_result = evaluate_binary(y_test, test_proba, best_th, "TEST 2023")

    result_df = pd.DataFrame([valid_result, test_result])
    result_path = OUT_DIR / "model_a_annual_metrics.csv"
    result_df.to_csv(str(result_path), index=False, encoding="utf-8-sig")

    pred_test = test_df[
        [
            "pole_id",
            "target_year",
            "y_highrisk_80",
            "target_max_ffdri",
            "target_highrisk_days",
        ]
    ].copy()

    pred_test["pred_proba"] = test_proba.astype(np.float32)
    pred_test["pred_label"] = (test_proba >= best_th).astype(np.int8)

    pred_path = OUT_DIR / "model_a_annual_test_2023_predictions.parquet"
    pred_test.to_parquet(str(pred_path), index=False)

    fi = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_gain": model.booster_.feature_importance(
                importance_type="gain"
            ),
            "importance_split": model.booster_.feature_importance(
                importance_type="split"
            ),
        }
    ).sort_values("importance_gain", ascending=False)

    fi_path = OUT_DIR / "model_a_annual_feature_importance.csv"
    fi.to_csv(str(fi_path), index=False, encoding="utf-8-sig")

    model_path = OUT_DIR / "model_a_annual_lightgbm.txt"
    model.booster_.save_model(str(model_path))

    print("\n✅ 저장 완료")
    print(f"metrics           : {result_path}")
    print(f"test predictions  : {pred_path}")
    print(f"feature importance: {fi_path}")
    print(f"model             : {model_path}")

    return model, result_df, fi


# =========================================================
# 11. main
# =========================================================
if __name__ == "__main__":
    print("=" * 80)
    print("MODEL A: Annual pole-level FFDRI>=80 prediction")
    print("=" * 80)

    check_input_files()

    make_yearly_labels()
    make_weather_yearly_features()
    make_all_fire_features()
    make_all_annual_datasets()
    train_model()

    print("\n🎉 전체 완료")