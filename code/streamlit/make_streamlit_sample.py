from pathlib import Path
import pandas as pd

# =========================================================
# 0. 경로 설정
# =========================================================

BASE_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/Cleaned_data")
OUT_DIR = BASE_DIR / "streamlit_sample_data"
OUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = BASE_DIR / "260174.csv"

RANDOM_STATE = 42

# 앱 시연용 pole 샘플 개수
N_PRIORITY = 10000
N_HIGH_RISK = 10000
N_NORMAL = 10000

# weather는 별도 탭에서 볼 샘플
N_WEATHER_SAMPLE = 50000


# =========================================================
# 1. 모델 결과 불러오기
# =========================================================

print("▶ 모델 결과 로드")
model = pd.read_csv(MODEL_PATH)

required_cols = ["pole_id", "lon", "lat", "decision", "priority_inspection"]
missing_cols = [c for c in required_cols if c not in model.columns]

if missing_cols:
    raise ValueError(f"260174.csv에 필수 컬럼이 없음: {missing_cols}")

model["decision_num"] = pd.to_numeric(model["decision"], errors="coerce")
model["priority_inspection"] = (
    pd.to_numeric(model["priority_inspection"], errors="coerce")
    .fillna(0)
    .astype(int)
)

# decision이 0/1인지 확률인지 자동 판단
decision_values = set(model["decision_num"].dropna().unique())

if decision_values.issubset({0, 1}):
    print("decision은 0/1 이진 결과로 판단")
    model["decision_binary"] = model["decision_num"].fillna(0).astype(int)
    model["risk_score"] = model["decision_binary"]
else:
    print("decision은 확률값으로 판단")
    model["risk_score"] = model["decision_num"]
    model["decision_binary"] = (model["risk_score"] >= 0.7).astype(int)

model["risk_status"] = "Normal"
model.loc[model["decision_binary"] == 1, "risk_status"] = "High risk"
model.loc[model["priority_inspection"] == 1, "risk_status"] = "Priority inspection"


# =========================================================
# 2. 모델 결과 샘플링
# =========================================================

def sample_or_all(df, n, label):
    if len(df) == 0:
        out = df.copy()
    elif len(df) > n:
        out = df.sample(n=n, random_state=RANDOM_STATE).copy()
    else:
        out = df.copy()

    out["sample_group"] = label
    return out


priority = model[model["priority_inspection"] == 1]

high_risk = model[
    (model["decision_binary"] == 1)
    & (model["priority_inspection"] == 0)
]

normal = model[
    (model["decision_binary"] == 0)
    & (model["priority_inspection"] == 0)
]

pole_sample = pd.concat(
    [
        sample_or_all(priority, N_PRIORITY, "priority_inspection"),
        sample_or_all(high_risk, N_HIGH_RISK, "high_risk"),
        sample_or_all(normal, N_NORMAL, "normal"),
    ],
    ignore_index=True,
)

pole_sample = pole_sample.drop_duplicates(subset=["pole_id"]).copy()
sample_pole_ids = set(pole_sample["pole_id"])

print("▶ pole 샘플 완료")
print(pole_sample["sample_group"].value_counts())
print("sample rows:", len(pole_sample))


# =========================================================
# 3. pole_id 기준 샘플링 함수
# =========================================================

def sample_csv_by_pole_id(file_path, pole_ids):
    if not file_path.exists():
        print(f"⚠️ 파일 없음: {file_path.name}")
        return None

    print(f"▶ pole_id 기준 샘플링: {file_path.name}")

    cols = pd.read_csv(file_path, nrows=0).columns.tolist()

    if "pole_id" not in cols:
        print(f"  pole_id 없음 → 건너뜀: {file_path.name}")
        return None

    chunks = []

    for chunk in pd.read_csv(file_path, chunksize=300000):
        chunk = chunk[chunk["pole_id"].isin(pole_ids)]
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        print(f"  매칭 행 없음: {file_path.name}")
        return None

    sampled = pd.concat(chunks, ignore_index=True)
    sampled = sampled.drop_duplicates(subset=["pole_id"]).copy()

    print(f"  rows: {len(sampled):,}, columns: {sampled.shape[1]:,}")
    return sampled


def prefix_columns(df, prefix):
    rename_dict = {
        c: f"{prefix}__{c}"
        for c in df.columns
        if c != "pole_id"
    }
    return df.rename(columns=rename_dict)


def save_csv(df, filename):
    out_path = OUT_DIR / filename
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  저장: {out_path.name}")
    return out_path


# =========================================================
# 4. 메인 데이터 시작
# =========================================================

main = pole_sample.copy()

save_csv(pole_sample, "model_result_sample.csv")


# =========================================================
# 5. 지형 데이터 join
# =========================================================

terrain_path = BASE_DIR / "terrain_features_v2.csv"
terrain = sample_csv_by_pole_id(terrain_path, sample_pole_ids)

if terrain is not None:
    save_csv(terrain, "terrain_features_v2_sample.csv")
    main = main.merge(prefix_columns(terrain, "terrain"), on="pole_id", how="left")


# =========================================================
# 6. 등산로 데이터 join
# =========================================================

trail_path = BASE_DIR / "pole_trail_features.csv"
trail = sample_csv_by_pole_id(trail_path, sample_pole_ids)

if trail is not None:
    save_csv(trail, "pole_trail_features_sample.csv")
    main = main.merge(prefix_columns(trail, "trail"), on="pole_id", how="left")


# =========================================================
# 7. pole_station_map join
# =========================================================

station_path = BASE_DIR / "pole_station_map.csv"
station = sample_csv_by_pole_id(station_path, sample_pole_ids)

if station is not None:
    save_csv(station, "pole_station_map_sample.csv")
    main = main.merge(prefix_columns(station, "station"), on="pole_id", how="left")


# =========================================================
# 8. 토지피복 전 연도 샘플링 + join
# =========================================================

landcover_files = [
    BASE_DIR / "pole_landcover_features_2017.csv",
    BASE_DIR / "pole_landcover_features_2019.csv",
    BASE_DIR / "pole_landcover_features_2021.csv",
    BASE_DIR / "pole_landcover_features_2023.csv",
    BASE_DIR / "pole_landcover_features_2025.csv",
]

landcover_long_list = []

for lc_path in landcover_files:
    year = lc_path.stem.split("_")[-1]

    lc = sample_csv_by_pole_id(lc_path, sample_pole_ids)

    if lc is None:
        continue

    save_csv(lc, f"pole_landcover_features_{year}_sample.csv")

    lc_long = lc.copy()
    lc_long["landcover_year"] = year
    landcover_long_list.append(lc_long)

    main = main.merge(
        prefix_columns(lc, f"lc{year}"),
        on="pole_id",
        how="left"
    )

if landcover_long_list:
    landcover_long = pd.concat(landcover_long_list, ignore_index=True)
    save_csv(landcover_long, "landcover_all_years_long_sample.csv")


# =========================================================
# 9. 임상도 전 기간 샘플링 + join
# =========================================================

forest_files = [
    BASE_DIR / "forest_features_2015_2019.csv",
    BASE_DIR / "forest_features_2020_2024.csv",
    BASE_DIR / "forest_features_2025.csv",
]

forest_long_list = []

for forest_path in forest_files:
    period = forest_path.stem.replace("forest_features_", "")

    forest = sample_csv_by_pole_id(forest_path, sample_pole_ids)

    if forest is None:
        continue

    save_csv(forest, f"forest_features_{period}_sample.csv")

    forest_long = forest.copy()
    forest_long["forest_period"] = period
    forest_long_list.append(forest_long)

    main = main.merge(
        prefix_columns(forest, f"forest{period}"),
        on="pole_id",
        how="left"
    )

if forest_long_list:
    forest_long_all = pd.concat(forest_long_list, ignore_index=True)
    save_csv(forest_long_all, "forest_all_periods_long_sample.csv")


# =========================================================
# 10. pole_meta_v2.gpkg 샘플링
# =========================================================

meta_path = BASE_DIR / "pole_meta_v2.gpkg"

if meta_path.exists():
    print("▶ pole_meta_v2.gpkg 샘플링")

    try:
        import geopandas as gpd

        meta = gpd.read_file(meta_path)
        meta = pd.DataFrame(meta.drop(columns="geometry", errors="ignore"))

        if "pole_id" in meta.columns:
            meta = meta[meta["pole_id"].isin(sample_pole_ids)]
            meta = meta.drop_duplicates(subset=["pole_id"]).copy()

            save_csv(meta, "pole_meta_v2_sample.csv")
            main = main.merge(prefix_columns(meta, "meta"), on="pole_id", how="left")

            print(f"  rows: {len(meta):,}, columns: {meta.shape[1]:,}")
        else:
            print("  pole_id 컬럼 없음 → meta 건너뜀")

    except Exception as e:
        print("  geopandas 로드 실패 → meta 건너뜀")
        print("  reason:", e)
else:
    print("⚠️ pole_meta_v2.gpkg 없음")


# =========================================================
# 11. 메인 wide 데이터 저장
# =========================================================

save_csv(main, "fire_risk_pole_app_sample_wide.csv")

print("▶ 메인 데이터 완료")
print("main rows:", len(main))
print("main columns:", main.shape[1])


# =========================================================
# 12. 화재 데이터 별도 샘플 저장
# =========================================================

def save_general_sample(file_path, out_name, n=None):
    if not file_path.exists():
        print(f"⚠️ 파일 없음: {file_path.name}")
        return None

    print(f"▶ 일반 샘플링: {file_path.name}")

    df = pd.read_csv(file_path)

    if n is not None and len(df) > n:
        df = df.sample(n=n, random_state=RANDOM_STATE).copy()

    save_csv(df, out_name)
    print(f"  rows: {len(df):,}, columns: {df.shape[1]:,}")

    return df


save_general_sample(
    BASE_DIR / "fire_clean.csv",
    "fire_clean_sample.csv"
)

save_general_sample(
    BASE_DIR / "wildfire_cleaned.csv",
    "wildfire_cleaned_sample.csv"
)


# =========================================================
# 13. 날씨 데이터 별도 샘플 저장
# =========================================================

save_general_sample(
    BASE_DIR / "weather_wind_dry_2014_2025_final.csv",
    "weather_wind_dry_sample.csv",
    n=N_WEATHER_SAMPLE
)


# =========================================================
# 14. 요약 파일 저장
# =========================================================

summary_rows = []

for csv_file in sorted(OUT_DIR.glob("*.csv")):
    temp = pd.read_csv(csv_file, nrows=5)

    with open(csv_file, "r", encoding="utf-8-sig") as f:
        row_count = sum(1 for _ in f) - 1

    summary_rows.append(
        {
            "file": csv_file.name,
            "rows": row_count,
            "columns": temp.shape[1],
        }
    )

summary = pd.DataFrame(summary_rows)
save_csv(summary, "sample_summary.csv")

print("✅ 전체 완료")
print("저장 폴더:", OUT_DIR)
print(summary)