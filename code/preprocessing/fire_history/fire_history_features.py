import os
import re
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.neighbors import BallTree
from scipy.sparse import csr_matrix


# ============================================================
# 0. paths
# ============================================================

base = os.path.expanduser("~/Downloads/deeplearning_project")

candidate_pole_paths = [
    f"{base}/03_output/pole_meta.csv",
    f"{base}/02_processed/pole_meta.csv",
    f"{base}/00_raw/pole_meta.csv",
    f"{base}/pole_meta.csv",
]

pole_path = None
for p in candidate_pole_paths:
    if os.path.exists(p):
        pole_path = p
        break

if pole_path is None:
    raise FileNotFoundError(
        "pole_meta.csv를 못 찾음. 아래 명령으로 위치 확인:\n"
        "find ~/Downloads/deeplearning_project -name 'pole_meta.csv'"
    )

fire_path = f"{base}/00_raw/WSQ000301.csv"

out_dir = f"{base}/03_output"
os.makedirs(out_dir, exist_ok=True)

out_path = f"{out_dir}/pole_fire_history_features_v3.csv"
cause_map_path = f"{out_dir}/fire_cause_column_map.csv"
summary_path = f"{out_dir}/fire_history_feature_summary.csv"

print(f"[PATH] pole: {pole_path}", flush=True)
print(f"[PATH] fire: {fire_path}", flush=True)
print(f"[PATH] out : {out_path}", flush=True)


# ============================================================
# 1. utilities
# ============================================================

def read_csv_safely(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949")


def safe_col_name(text):
    text = str(text).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^\w가-힣]+", "_", text)
    text = text.strip("_")
    return text


def make_incidence_matrix(indices, n_poles, n_fires):
    """
    BallTree.query_radius 결과를 pole-fire sparse matrix로 변환.
    shape = (n_poles, n_fires)
    """
    row_counts = np.fromiter((len(x) for x in indices), dtype=np.int64, count=n_poles)
    rows = np.repeat(np.arange(n_poles), row_counts)

    if row_counts.sum() == 0:
        cols = np.array([], dtype=np.int64)
    else:
        cols = np.concatenate(indices).astype(np.int64)

    data = np.ones(len(cols), dtype=np.int8)
    return csr_matrix((data, (rows, cols)), shape=(n_poles, n_fires))


def sparse_count(mat, flags):
    return np.asarray(mat @ flags.astype(np.int32)).ravel()


def sparse_sum(mat, values):
    return np.asarray(mat @ values.astype(float)).ravel()


def safe_mean(sum_arr, count_arr):
    out = np.zeros_like(sum_arr, dtype=float)
    mask = count_arr > 0
    out[mask] = sum_arr[mask] / count_arr[mask]
    return out


def max_by_indices(indices, values, default=0.0):
    out = np.full(len(indices), default, dtype=float)
    for i, idxs in enumerate(indices):
        if len(idxs) > 0:
            out[i] = float(np.nanmax(values[idxs]))
    return out


def min_by_indices(indices, values, default=-1):
    out = np.full(len(indices), default, dtype=float)
    for i, idxs in enumerate(indices):
        if len(idxs) > 0:
            vals = values[idxs]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                out[i] = float(np.nanmin(vals))
    return out


def latest_year_by_indices(indices, years, default=-1):
    out = np.full(len(indices), default, dtype=np.int32)
    for i, idxs in enumerate(indices):
        if len(idxs) > 0:
            vals = years[idxs]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                out[i] = int(np.nanmax(vals))
    return out


def earliest_year_by_indices(indices, years, default=-1):
    out = np.full(len(indices), default, dtype=np.int32)
    for i, idxs in enumerate(indices):
        if len(idxs) > 0:
            vals = years[idxs]
            vals = vals[~np.isnan(vals)]
            if len(vals) > 0:
                out[i] = int(np.nanmin(vals))
    return out


# ============================================================
# 2. read data
# ============================================================

t0 = time.time()

pole = read_csv_safely(pole_path)
fire = read_csv_safely(fire_path)

print(f"[READ] pole shape: {pole.shape}", flush=True)
print(f"[READ] fire shape: {fire.shape}", flush=True)

required_pole_cols = ["pole_id", "lon", "lat"]
missing_pole = [c for c in required_pole_cols if c not in pole.columns]
if missing_pole:
    raise ValueError(f"pole_meta.csv에 필요한 컬럼 없음: {missing_pole}")

required_fire_cols = [
    "FRFR_OCCRR_LCTN_XCRD",
    "FRFR_OCCRR_LCTN_YCRD",
    "OCCRR_YR",
    "OCCRR_MNT",
    "FRFR_DMG_AREA",
    "FRFR_OCCRR_CAUS_NM",
]
missing_fire = [c for c in required_fire_cols if c not in fire.columns]
if missing_fire:
    raise ValueError(f"WSQ000301.csv에 필요한 컬럼 없음: {missing_fire}")


# ============================================================
# 3. clean fire data
# ============================================================

fire = fire.copy()
fire["fire_event_id"] = np.arange(len(fire), dtype=np.int32)

fire = fire.dropna(
    subset=["FRFR_OCCRR_LCTN_XCRD", "FRFR_OCCRR_LCTN_YCRD"]
).copy()

fire["fire_lon"] = pd.to_numeric(fire["FRFR_OCCRR_LCTN_XCRD"], errors="coerce")
fire["fire_lat"] = pd.to_numeric(fire["FRFR_OCCRR_LCTN_YCRD"], errors="coerce")
fire = fire.dropna(subset=["fire_lon", "fire_lat"]).copy()

fire["fire_year"] = pd.to_numeric(fire["OCCRR_YR"], errors="coerce")
fire["fire_month"] = pd.to_numeric(fire["OCCRR_MNT"], errors="coerce")
fire["damage_area"] = pd.to_numeric(fire["FRFR_DMG_AREA"], errors="coerce").fillna(0)

fire["cause"] = fire["FRFR_OCCRR_CAUS_NM"].astype(str).str.strip()
fire.loc[fire["cause"].isin(["", "nan", "None"]), "cause"] = "미상"

print(f"[CLEAN] fire with valid coordinates: {fire.shape}", flush=True)

print("[CAUSE COUNTS]")
print(fire["cause"].value_counts(), flush=True)

print("[YEAR RANGE]")
print(fire["fire_year"].min(), "~", fire["fire_year"].max(), flush=True)


# ============================================================
# 4. GeoDataFrame and coordinates
# ============================================================

pole_gdf = gpd.GeoDataFrame(
    pole[["pole_id", "lon", "lat"]].copy(),
    geometry=gpd.points_from_xy(pole["lon"], pole["lat"]),
    crs="EPSG:4326",
)

fire_gdf = gpd.GeoDataFrame(
    fire.copy(),
    geometry=gpd.points_from_xy(fire["fire_lon"], fire["fire_lat"]),
    crs="EPSG:4326",
)

pole_gdf = pole_gdf.to_crs("EPSG:5179")
fire_gdf = fire_gdf.to_crs("EPSG:5179")

pole_xy = np.column_stack([pole_gdf.geometry.x.values, pole_gdf.geometry.y.values])
fire_xy = np.column_stack([fire_gdf.geometry.x.values, fire_gdf.geometry.y.values])

n_poles = len(pole_gdf)
n_fires = len(fire_gdf)

print("[GEO] CRS converted to EPSG:5179", flush=True)
print(f"[GEO] pole_xy: {pole_xy.shape}, fire_xy: {fire_xy.shape}", flush=True)


# ============================================================
# 5. BallTree
# ============================================================

tree = BallTree(fire_xy, metric="euclidean")
print("[TREE] BallTree built", flush=True)


# ============================================================
# 6. nearest fire features
# ============================================================

dist_m, nearest_idx = tree.query(pole_xy, k=1)
nearest_idx = nearest_idx[:, 0]
dist_m = dist_m[:, 0]

feature_dict = {
    "pole_id": pole_gdf["pole_id"].values,

    # 두 naming 모두 제공
    "distance_to_nearest_fire": dist_m,
    "nearest_fire_distance_m": dist_m,
    "nearest_fire_distance_km": dist_m / 1000.0,

    "nearest_fire_id": fire_gdf["fire_event_id"].values[nearest_idx],
    "nearest_fire_year": fire_gdf["fire_year"].values[nearest_idx],
    "nearest_fire_month": fire_gdf["fire_month"].values[nearest_idx],
    "nearest_fire_damage_area": fire_gdf["damage_area"].values[nearest_idx],
}

# 참고용 문자열. 모델 입력에서는 제외해도 됨.
nearest_cause = fire_gdf["cause"].values[nearest_idx]

max_year = int(np.nanmax(fire_gdf["fire_year"].values))
nearest_year = feature_dict["nearest_fire_year"]
feature_dict["years_since_nearest_fire"] = max_year - nearest_year

print("[DONE] nearest fire features", flush=True)


# ============================================================
# 7. common fire arrays
# ============================================================

years = fire_gdf["fire_year"].values.astype(float)
months = fire_gdf["fire_month"].values.astype(float)
damage = fire_gdf["damage_area"].fillna(0).values.astype(float)
causes = fire_gdf["cause"].fillna("미상").astype(str).values

recent_3yr_start = max_year - 2
recent_5yr_start = max_year - 4
recent_10yr_start = max_year - 9

flags_recent_3yr = years >= recent_3yr_start
flags_recent_5yr = years >= recent_5yr_start
flags_recent_10yr = years >= recent_10yr_start

# 공식 산불위험기간: 11월~익년 5월
flags_risk_season = np.isin(months, [11, 12, 1, 2, 3, 4, 5])

# 봄철/초봄/가을겨울 보조
flags_spring_2_5 = np.isin(months, [2, 3, 4, 5])
flags_winter_11_2 = np.isin(months, [11, 12, 1, 2])
flags_high_spring_3_4 = np.isin(months, [3, 4])

print(f"[INFO] max_year: {max_year}", flush=True)
print(f"[INFO] recent 3yr: {recent_3yr_start}~{max_year}", flush=True)
print(f"[INFO] recent 5yr: {recent_5yr_start}~{max_year}", flush=True)
print(f"[INFO] recent 10yr: {recent_10yr_start}~{max_year}", flush=True)


# ============================================================
# 8. radius features
# ============================================================

radii = {
    "1km": 1000,
    "3km": 3000,
    "5km": 5000,
    "10km": 10000,
}

idx5 = None
mat5 = None

for label, radius_m in radii.items():
    print(f"[QUERY] radius {label}", flush=True)

    idxs = tree.query_radius(pole_xy, r=radius_m)
    mat = make_incidence_matrix(idxs, n_poles, n_fires)

    count = np.asarray(mat.sum(axis=1)).ravel().astype(np.int32)
    feature_dict[f"fire_count_{label}"] = count

    radius_km = radius_m / 1000.0
    area_km2 = np.pi * radius_km * radius_km
    feature_dict[f"fire_density_{label}_per_km2"] = count / area_km2

    # 최근성
    feature_dict[f"recent_fire_count_3yr_{label}"] = sparse_count(mat, flags_recent_3yr).astype(np.int32)
    feature_dict[f"recent_fire_count_5yr_{label}"] = sparse_count(mat, flags_recent_5yr).astype(np.int32)
    feature_dict[f"recent_fire_count_10yr_{label}"] = sparse_count(mat, flags_recent_10yr).astype(np.int32)

    # 계절성
    feature_dict[f"risk_season_fire_count_{label}"] = sparse_count(mat, flags_risk_season).astype(np.int32)
    feature_dict[f"spring_fire_count_{label}"] = sparse_count(mat, flags_spring_2_5).astype(np.int32)
    feature_dict[f"winter_fire_count_{label}"] = sparse_count(mat, flags_winter_11_2).astype(np.int32)
    feature_dict[f"high_spring_fire_count_{label}"] = sparse_count(mat, flags_high_spring_3_4).astype(np.int32)

    # 피해면적
    damage_sum = sparse_sum(mat, damage)
    feature_dict[f"fire_damage_sum_{label}"] = damage_sum
    feature_dict[f"fire_damage_mean_{label}"] = safe_mean(damage_sum, count)

    # ratio 계열. count가 0이면 0으로 둠.
    feature_dict[f"recent_fire_ratio_5yr_{label}"] = safe_mean(
        feature_dict[f"recent_fire_count_5yr_{label}"].astype(float),
        count
    )
    feature_dict[f"risk_season_fire_ratio_{label}"] = safe_mean(
        feature_dict[f"risk_season_fire_count_{label}"].astype(float),
        count
    )
    feature_dict[f"spring_fire_ratio_{label}"] = safe_mean(
        feature_dict[f"spring_fire_count_{label}"].astype(float),
        count
    )

    # 5km는 원인/월별/연도별/최신연도 계산에 재사용
    if label == "5km":
        idx5 = idxs
        mat5 = mat
        feature_dict["fire_damage_max_5km"] = max_by_indices(idx5, damage)

    print(f"[DONE] radius {label}", flush=True)


# ============================================================
# 9. 5km temporal detail
# ============================================================

print("[DETAIL] 5km temporal details", flush=True)

# 5km 내 최초/최근 산불 연도
last_fire_year_5km = latest_year_by_indices(idx5, years, default=-1)
first_fire_year_5km = earliest_year_by_indices(idx5, years, default=-1)

feature_dict["first_fire_year_5km"] = first_fire_year_5km
feature_dict["last_fire_year_5km"] = last_fire_year_5km

# 5km 내 산불 없으면 999로 둠
years_since_last = np.where(last_fire_year_5km >= 0, max_year - last_fire_year_5km, 999)
feature_dict["years_since_last_fire_5km"] = years_since_last.astype(np.int32)

# 월별 산불 건수
for m in range(1, 13):
    flags = months == m
    feature_dict[f"fire_count_month_{m:02d}_5km"] = sparse_count(mat5, flags).astype(np.int32)

# 연도별 산불 건수
unique_years = sorted(pd.Series(years).dropna().astype(int).unique())
for y in unique_years:
    flags = years == y
    feature_dict[f"fire_count_year_{y}_5km"] = sparse_count(mat5, flags).astype(np.int32)

print("[DONE] monthly/yearly counts within 5km", flush=True)


# ============================================================
# 10. cause-specific features within 5km
# ============================================================

print("[DETAIL] 5km cause-specific features", flush=True)

cause_name_map = {
    "입산자실화": "hiker_accident",
    "기타": "other",
    "쓰레기소각": "waste_burning",
    "농산부산물소각": "agri_waste_burning",
    "건축물화재비화": "building_fire_spread",
    "담뱃불실화": "cigarette",
    "성묘객실화": "grave_visitor",
}

unique_causes = sorted(pd.Series(causes).dropna().unique())
cause_records = []

for cause in unique_causes:
    cause_key = cause_name_map.get(cause, safe_col_name(cause))
    flags = causes == cause

    count_col = f"cause_{cause_key}_count_5km"
    damage_col = f"cause_{cause_key}_damage_sum_5km"
    ratio_col = f"cause_{cause_key}_ratio_5km"

    count_arr = sparse_count(mat5, flags).astype(np.int32)
    damage_arr = sparse_sum(mat5, damage * flags.astype(float))

    feature_dict[count_col] = count_arr
    feature_dict[damage_col] = damage_arr
    feature_dict[ratio_col] = safe_mean(count_arr.astype(float), feature_dict["fire_count_5km"])

    cause_records.append({
        "cause_original": cause,
        "cause_key": cause_key,
        "count_feature_column": count_col,
        "damage_feature_column": damage_col,
        "ratio_feature_column": ratio_col,
        "fire_count_total": int(flags.sum()),
        "damage_sum_total": float((damage * flags.astype(float)).sum()),
    })

cause_map = pd.DataFrame(cause_records)
cause_map.to_csv(cause_map_path, index=False, encoding="utf-8-sig")

print("[DONE] cause-specific features", flush=True)
print(f"[SAVE] cause map: {cause_map_path}", flush=True)


# ============================================================
# 11. grouped cause features
# ============================================================

human_causes = [
    "입산자실화",
    "쓰레기소각",
    "농산부산물소각",
    "담뱃불실화",
    "성묘객실화",
    "건축물화재비화",
]

burning_causes = ["쓰레기소각", "농산부산물소각"]
access_activity_causes = ["입산자실화", "성묘객실화", "담뱃불실화"]
structure_spread_causes = ["건축물화재비화"]

group_defs = {
    "human_cause": human_causes,
    "burning_cause": burning_causes,
    "access_activity_cause": access_activity_causes,
    "structure_spread_cause": structure_spread_causes,
}

for group_name, group_causes in group_defs.items():
    flags = np.isin(causes, group_causes)

    count_arr = sparse_count(mat5, flags).astype(np.int32)
    damage_arr = sparse_sum(mat5, damage * flags.astype(float))

    feature_dict[f"{group_name}_fire_count_5km"] = count_arr
    feature_dict[f"{group_name}_fire_damage_sum_5km"] = damage_arr
    feature_dict[f"{group_name}_fire_ratio_5km"] = safe_mean(
        count_arr.astype(float),
        feature_dict["fire_count_5km"]
    )

print("[DONE] grouped cause features", flush=True)


# ============================================================
# 12. optional nearest cause
# ============================================================

# 모델용 숫자 feature 파일을 깔끔하게 유지하고 싶으면 nearest_fire_cause는 제외해도 됨.
# 그래도 해석용으로 필요할 수 있어서 포함.
feature_dict["nearest_fire_cause"] = nearest_cause


# ============================================================
# 13. build DataFrame, validate, save
# ============================================================

features = pd.DataFrame(feature_dict)

print("[CHECK] features shape:", features.shape, flush=True)
print("[CHECK] unique pole_id:", features["pole_id"].nunique(), flush=True)
print("[CHECK] duplicated pole_id:", features["pole_id"].duplicated().sum(), flush=True)

na_cols = features.isna().sum()
na_cols = na_cols[na_cols > 0]

if len(na_cols) > 0:
    print("[WARN] NA columns:", flush=True)
    print(na_cols, flush=True)
else:
    print("[CHECK] no missing values in fire features", flush=True)

features.to_csv(out_path, index=False, encoding="utf-8-sig")

# summary 저장
summary = pd.DataFrame({
    "feature": features.columns,
    "dtype": [str(features[c].dtype) for c in features.columns],
    "missing_count": [int(features[c].isna().sum()) for c in features.columns],
    "n_unique": [int(features[c].nunique(dropna=False)) for c in features.columns],
})
summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("[SAVE] complete", flush=True)
print(features.head(), flush=True)
print(features.shape, flush=True)
print(f"[OUT] {out_path}", flush=True)
print(f"[SUMMARY] {summary_path}", flush=True)
print(f"[TIME] {time.time() - t0:.2f} sec", flush=True)