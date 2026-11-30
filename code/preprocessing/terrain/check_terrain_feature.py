import pandas as pd
import numpy as np
from pathlib import Path

# =========================
# 경로 설정
# =========================
path = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/terrain_features.csv"

out_dir = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/terrain_check")
out_dir.mkdir(parents=True, exist_ok=True)

# =========================
# 로드
# =========================
print("CSV 불러오는 중...")
df = pd.read_csv(path)

print("\n=== BASIC INFO ===")
print("shape:", df.shape)
print("columns:", len(df.columns))
print("row count:", len(df))

# =========================
# pole_id 확인
# =========================
print("\n=== POLE_ID CHECK ===")
if "pole_id" in df.columns:
    print("pole_id unique:", df["pole_id"].nunique())
    print("pole_id duplicated rows:", df["pole_id"].duplicated().sum())
    print("pole_id null:", df["pole_id"].isna().sum())
else:
    print("pole_id 컬럼 없음")

# =========================
# 결측값 확인
# =========================
print("\n=== MISSING VALUE CHECK ===")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_ratio_percent": df.isna().mean() * 100,
    "dtype": df.dtypes.astype(str)
}).sort_values("missing_ratio_percent", ascending=False)

missing_nonzero = missing[missing["missing_count"] > 0]

print("\n결측 있는 컬럼 수:", len(missing_nonzero))
print(missing_nonzero.head(50))

missing.to_csv(out_dir / "terrain_missing_summary.csv", encoding="utf-8-sig")

# =========================
# 전부 NaN인 컬럼
# =========================
all_nan_cols = missing[missing["missing_ratio_percent"] == 100].index.tolist()

print("\n=== ALL NAN COLUMNS ===")
print("전부 NaN 컬럼 수:", len(all_nan_cols))
print(all_nan_cols)

# =========================
# 거의 다 NaN인 컬럼
# =========================
high_nan_cols = missing[missing["missing_ratio_percent"] >= 80].index.tolist()

print("\n=== HIGH NAN COLUMNS >= 80% ===")
print("80% 이상 NaN 컬럼 수:", len(high_nan_cols))
print(high_nan_cols)

# =========================
# numeric 컬럼 기본 통계
# =========================
print("\n=== NUMERIC SUMMARY ===")

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if "pole_id" in num_cols:
    num_cols.remove("pole_id")

summary = df[num_cols].describe().T
summary["missing_count"] = df[num_cols].isna().sum()
summary["missing_ratio_percent"] = df[num_cols].isna().mean() * 100

summary.to_csv(out_dir / "terrain_numeric_summary.csv", encoding="utf-8-sig")

print(summary.head(30))

# =========================
# 무한대 값 확인
# =========================
print("\n=== INF CHECK ===")

inf_counts = {}
for col in num_cols:
    s = df[col]
    inf_counts[col] = np.isinf(s).sum()

inf_df = pd.DataFrame({
    "inf_count": pd.Series(inf_counts)
}).sort_values("inf_count", ascending=False)

inf_nonzero = inf_df[inf_df["inf_count"] > 0]

print("inf 있는 컬럼 수:", len(inf_nonzero))
print(inf_nonzero.head(50))

inf_df.to_csv(out_dir / "terrain_inf_summary.csv", encoding="utf-8-sig")

# =========================
# 값이 하나뿐인 컬럼 확인
# =========================
print("\n=== CONSTANT COLUMNS ===")

constant_cols = []
for col in num_cols:
    nunique = df[col].nunique(dropna=True)
    if nunique <= 1:
        constant_cols.append(col)

print("상수 컬럼 수:", len(constant_cols))
print(constant_cols)

pd.DataFrame({"constant_col": constant_cols}).to_csv(
    out_dir / "terrain_constant_columns.csv",
    index=False,
    encoding="utf-8-sig"
)

# =========================
# raster별 결측률 요약
# =========================
print("\n=== RASTER GROUP MISSING SUMMARY ===")

records = []

for col in df.columns:
    if col == "pole_id":
        continue

    # 예: aspect_point, aspect_90m_mean, aspect_500m_max
    if col.endswith("_point"):
        raster_name = col.replace("_point", "")
        stat = "point"
    elif col.endswith("_90m_mean"):
        raster_name = col.replace("_90m_mean", "")
        stat = "90m_mean"
    elif col.endswith("_90m_max"):
        raster_name = col.replace("_90m_max", "")
        stat = "90m_max"
    elif col.endswith("_500m_mean"):
        raster_name = col.replace("_500m_mean", "")
        stat = "500m_mean"
    elif col.endswith("_500m_max"):
        raster_name = col.replace("_500m_max", "")
        stat = "500m_max"
    else:
        raster_name = "unknown"
        stat = "unknown"

    records.append({
        "raster": raster_name,
        "stat": stat,
        "column": col,
        "missing_count": df[col].isna().sum(),
        "missing_ratio_percent": df[col].isna().mean() * 100,
        "min": df[col].min(skipna=True) if pd.api.types.is_numeric_dtype(df[col]) else None,
        "max": df[col].max(skipna=True) if pd.api.types.is_numeric_dtype(df[col]) else None,
        "mean": df[col].mean(skipna=True) if pd.api.types.is_numeric_dtype(df[col]) else None,
    })

group_missing = pd.DataFrame(records)
group_missing = group_missing.sort_values(["raster", "stat"])

group_missing.to_csv(out_dir / "terrain_raster_group_summary.csv", index=False, encoding="utf-8-sig")

print(group_missing.head(50))

# =========================
# 주요 컬럼만 빠르게 보기
# =========================
print("\n=== TOP 50 MISSING COLUMNS ===")
print(missing.head(50))

print("\n저장 완료:")
print(out_dir)