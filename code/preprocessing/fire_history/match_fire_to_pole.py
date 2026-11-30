import os
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.neighbors import BallTree


# =========================
# 0. paths
# =========================
base = os.path.expanduser("~/Downloads/deeplearning_project")

# pole_meta.csv 위치가 다르면 여기만 바꾸면 됨
candidate_pole_paths = [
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
        "pole_meta.csv를 못 찾음. 터미널에서 다음으로 위치 확인:\n"
        "find ~/Downloads/deeplearning_project -name 'pole_meta.csv'"
    )

fire_path = f"{base}/00_raw/WSQ000301.csv"
out_path = f"{base}/02_processed/pole_fire_history_features.csv"

os.makedirs(os.path.dirname(out_path), exist_ok=True)

print(f"[PATH] pole: {pole_path}", flush=True)
print(f"[PATH] fire: {fire_path}", flush=True)
print(f"[PATH] out : {out_path}", flush=True)


# =========================
# 1. read data
# =========================
t0 = time.time()

pole = pd.read_csv(pole_path)
fire = pd.read_csv(fire_path, encoding="utf-8-sig")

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


# =========================
# 2. clean fire data
# =========================
fire = fire.dropna(
    subset=["FRFR_OCCRR_LCTN_XCRD", "FRFR_OCCRR_LCTN_YCRD"]
).copy()

fire["fire_lon"] = pd.to_numeric(fire["FRFR_OCCRR_LCTN_XCRD"], errors="coerce")
fire["fire_lat"] = pd.to_numeric(fire["FRFR_OCCRR_LCTN_YCRD"], errors="coerce")
fire = fire.dropna(subset=["fire_lon", "fire_lat"]).copy()

fire["fire_year"] = pd.to_numeric(fire["OCCRR_YR"], errors="coerce")
fire["fire_month"] = pd.to_numeric(fire["OCCRR_MNT"], errors="coerce")
fire["damage_area"] = pd.to_numeric(fire["FRFR_DMG_AREA"], errors="coerce").fillna(0)
fire["cause"] = fire["FRFR_OCCRR_CAUS_NM"].astype(str)

print(f"[CLEAN] fire with valid coordinates: {fire.shape}", flush=True)


# =========================
# 3. make GeoDataFrame
# =========================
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

# meter CRS
pole_gdf = pole_gdf.to_crs("EPSG:5179")
fire_gdf = fire_gdf.to_crs("EPSG:5179")

pole_xy = np.column_stack([pole_gdf.geometry.x.values, pole_gdf.geometry.y.values])
fire_xy = np.column_stack([fire_gdf.geometry.x.values, fire_gdf.geometry.y.values])

print("[GEO] CRS converted to EPSG:5179", flush=True)
print(f"[GEO] pole_xy: {pole_xy.shape}, fire_xy: {fire_xy.shape}", flush=True)


# =========================
# 4. BallTree
# =========================
tree = BallTree(fire_xy, metric="euclidean")

print("[TREE] BallTree built", flush=True)


# =========================
# 5. nearest fire distance
# =========================
dist, idx = tree.query(pole_xy, k=1)

features = pd.DataFrame({
    "pole_id": pole_gdf["pole_id"].values,
    "distance_to_nearest_fire": dist[:, 0],
})

print("[DONE] nearest fire distance", flush=True)


# =========================
# 6. radius query once
# =========================
idx_1km = tree.query_radius(pole_xy, r=1000)
print("[DONE] query radius 1km", flush=True)

idx_5km = tree.query_radius(pole_xy, r=5000)
print("[DONE] query radius 5km", flush=True)

idx_10km = tree.query_radius(pole_xy, r=10000)
print("[DONE] query radius 10km", flush=True)

features["fire_count_1km"] = np.array([len(x) for x in idx_1km], dtype=np.int32)
features["fire_count_5km"] = np.array([len(x) for x in idx_5km], dtype=np.int32)
features["fire_count_10km"] = np.array([len(x) for x in idx_10km], dtype=np.int32)

print("[DONE] fire count 1/5/10km", flush=True)


# =========================
# 7. derived 5km features
# =========================
# recent 5 years: 데이터가 2014~2023이면 2019~2023
max_year = int(np.nanmax(fire_gdf["fire_year"].values))
recent_start_year = max_year - 4

recent_flags = (fire_gdf["fire_year"].values >= recent_start_year)
features["recent_fire_count_5yr_5km"] = np.array(
    [int(recent_flags[x].sum()) for x in idx_5km],
    dtype=np.int32,
)

print(f"[DONE] recent 5yr count, 기준: {recent_start_year}~{max_year}", flush=True)

damage = fire_gdf["damage_area"].fillna(0).values
features["fire_damage_sum_5km"] = np.array(
    [float(damage[x].sum()) for x in idx_5km],
    dtype=float,
)

print("[DONE] damage sum 5km", flush=True)

human_causes = [
    "입산자실화",
    "쓰레기소각",
    "농산부산물소각",
    "담뱃불실화",
    "성묘객실화",
    "건축물화재비화",
]

human_flags = fire_gdf["cause"].isin(human_causes).values
features["human_cause_fire_count_5km"] = np.array(
    [int(human_flags[x].sum()) for x in idx_5km],
    dtype=np.int32,
)

print("[DONE] human cause count 5km", flush=True)

spring_flags = fire_gdf["fire_month"].isin([2, 3, 4, 5]).values
features["spring_fire_count_5km"] = np.array(
    [int(spring_flags[x].sum()) for x in idx_5km],
    dtype=np.int32,
)

print("[DONE] spring fire count 5km", flush=True)


# =========================
# 8. save
# =========================
features.to_csv(out_path, index=False, encoding="utf-8-sig")

print("[SAVE] complete", flush=True)
print(features.head(), flush=True)
print(features.shape, flush=True)
print(f"[OUT] {out_path}", flush=True)
print(f"[TIME] {time.time() - t0:.2f} sec", flush=True)