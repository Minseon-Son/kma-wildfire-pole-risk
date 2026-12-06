from pathlib import Path
import pandas as pd

BASE_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/Cleaned_data/streamlit_sample_data")
OUT_DIR = BASE_DIR / "app_light"
OUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_PER_GROUP = 4000   # priority / high_risk / normal 각각 4000개 -> 총 약 12,000개
N_WEATHER = 20000


def save(df, name):
    path = OUT_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"saved: {name} | rows={len(df):,}, cols={df.shape[1]:,}")
    return path


def stratified_sample(df, group_col="sample_group", n_per_group=4000):
    parts = []

    for group, part in df.groupby(group_col):
        if len(part) > n_per_group:
            parts.append(part.sample(n=n_per_group, random_state=RANDOM_STATE))
        else:
            parts.append(part)

    return pd.concat(parts, ignore_index=True)


def select_cols(df, base_cols=None, keywords=None):
    if base_cols is None:
        base_cols = []
    if keywords is None:
        keywords = []

    selected = []

    for c in base_cols:
        if c in df.columns:
            selected.append(c)

    for c in df.columns:
        lower = c.lower()
        if any(k.lower() in lower for k in keywords):
            selected.append(c)

    selected = list(dict.fromkeys(selected))
    return df[selected].copy()


def join_light(base, file_name, prefix, base_cols=None, keywords=None):
    path = BASE_DIR / file_name

    if not path.exists():
        print(f"skip, file not found: {file_name}")
        return base

    df = pd.read_csv(path, low_memory=False)

    if "pole_id" not in df.columns:
        print(f"skip, no pole_id: {file_name}")
        return base

    df = df[df["pole_id"].isin(set(base["pole_id"]))].copy()

    keep = ["pole_id"]
    if base_cols:
        keep += base_cols

    df = select_cols(df, base_cols=keep, keywords=keywords)
    df = df.drop_duplicates("pole_id")

    rename = {
        c: f"{prefix}__{c}"
        for c in df.columns
        if c != "pole_id"
    }
    df = df.rename(columns=rename)

    out = base.merge(df, on="pole_id", how="left")
    print(f"joined: {file_name} -> shape={out.shape}")
    return out


# =========================================================
# 1. 모델 결과 샘플 줄이기
# =========================================================
model = pd.read_csv(BASE_DIR / "model_result_sample.csv", low_memory=False)

model_light = stratified_sample(model, n_per_group=N_PER_GROUP)

# 지도 표시용 좌표 결측 제거
model_light = model_light.dropna(subset=["lon", "lat"]).copy()

save(model_light, "model_result_light.csv")

pole_ids = set(model_light["pole_id"])

# =========================================================
# 2. pole-level main light 만들기
# =========================================================
main = model_light.copy()

main = join_light(
    main,
    "pole_meta_v2_sample.csv",
    prefix="meta",
    base_cols=["pole_id"],
    keywords=["SIGUNGU", "ADM", "GRID", "address"]
)

main = join_light(
    main,
    "terrain_features_v2_sample.csv",
    prefix="terrain",
    base_cols=["pole_id"],
    keywords=[
        "slope",
        "tpi",
        "tri",
        "topidx",
        "solar",
        "spi",
        "curvature",
        "aspect"
    ]
)

main = join_light(
    main,
    "pole_trail_features_sample.csv",
    prefix="trail",
    base_cols=["pole_id"],
    keywords=[
        "nearest_trail",
        "trail_count",
        "has_trail",
        "trail_density",
        "trail_up_time",
        "trail_control",
        "trail_closed",
        "PMNTN"
    ]
)

main = join_light(
    main,
    "pole_station_map_sample.csv",
    prefix="station",
    base_cols=["pole_id"],
    keywords=["stn", "station"]
)

# 너무 많은 컬럼이 들어갔으면 여기서 한번 더 정리
important_front = [
    "pole_id",
    "lon",
    "lat",
    "decision",
    "decision_binary",
    "risk_score",
    "priority_inspection",
    "risk_status",
    "sample_group",
]

front = [c for c in important_front if c in main.columns]
others = [c for c in main.columns if c not in front]
main = main[front + others]

save(main, "pole_app_light.csv")


# =========================================================
# 3. landcover long 가볍게 만들기
# =========================================================
lc_path = BASE_DIR / "landcover_all_years_long_sample.csv"

if lc_path.exists():
    lc = pd.read_csv(lc_path, low_memory=False)
    lc = lc[lc["pole_id"].isin(pole_ids)].copy()

    lc_keep_keywords = [
        "pole_id",
        "landcover_year",
        "landcover_class",
        "dominant_class",
        "dominant_class_ratio",
        "point_class_ratio",
        "forest",
        "grass",
        "agriculture",
        "urban",
        "transport",
        "water",
        "bareland",
        "wetland"
    ]

    lc_cols = []
    for c in lc.columns:
        if any(k.lower() in c.lower() for k in lc_keep_keywords):
            lc_cols.append(c)

    lc = lc[list(dict.fromkeys(lc_cols))].copy()
    save(lc, "landcover_long_light.csv")


# =========================================================
# 4. forest long 가볍게 만들기
# =========================================================
forest_path = BASE_DIR / "forest_all_periods_long_sample.csv"

if forest_path.exists():
    forest = pd.read_csv(forest_path, low_memory=False)
    forest = forest[forest["pole_id"].isin(pole_ids)].copy()

    forest_keep_keywords = [
        "pole_id",
        "forest_period",
        "forest_",
        "stocked",
        "artificial",
        "natural",
        "old",
        "large_diameter",
        "high_density",
        "tall",
        "pine_group",
        "age_class",
        "diameter_class",
        "density_score",
        "height_mid",
        "nearest"
    ]

    forest_cols = []
    for c in forest.columns:
        if any(k.lower() in c.lower() for k in forest_keep_keywords):
            forest_cols.append(c)

    forest = forest[list(dict.fromkeys(forest_cols))].copy()
    save(forest, "forest_long_light.csv")


# =========================================================
# 5. weather 가볍게 만들기
# =========================================================
weather_path = BASE_DIR / "weather_wind_dry_sample.csv"

if weather_path.exists():
    weather = pd.read_csv(weather_path, low_memory=False)

    if len(weather) > N_WEATHER:
        weather = weather.sample(n=N_WEATHER, random_state=RANDOM_STATE).copy()

    save(weather, "weather_light.csv")


# =========================================================
# 6. fire / wildfire는 그대로 light에 복사
# =========================================================
fire_path = BASE_DIR / "fire_clean_sample.csv"

if fire_path.exists():
    fire = pd.read_csv(fire_path, low_memory=False)
    save(fire, "fire_clean_light.csv")

wildfire_path = BASE_DIR / "wildfire_cleaned_sample.csv"

if wildfire_path.exists():
    wildfire = pd.read_csv(wildfire_path, low_memory=False)
    save(wildfire, "wildfire_cleaned_light.csv")

