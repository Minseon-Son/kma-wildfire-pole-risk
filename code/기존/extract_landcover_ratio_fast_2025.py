import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import uniform_filter, distance_transform_edt
from pathlib import Path


# =========================================================
# 0. 경로 설정
# =========================================================

POLE_PATH = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"
POLE_LAYER = "pole_meta_5179__pole_metadata"

POINT_LC_PATH = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_landcover_point_2023.csv"

LC_RASTER = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/landcover_group_2023_90m.tif"

OUT_PATH = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_landcover_features_2023.csv"

BUFFER_M = 500


# =========================================================
# 1. group code 정의
# =========================================================

# raster group code
# 0 = nodata
# 1 = forest
# 2 = grass
# 3 = managed_grass
# 4 = agriculture
# 5 = urban_facility
# 6 = transport_infra
# 7 = wetland
# 8 = bareland
# 9 = water
# 10 = other

GROUP_CODE_TO_NAME = {
    0: "nodata",
    1: "forest",
    2: "grass",
    3: "managed_grass",
    4: "agriculture",
    5: "urban_facility",
    6: "transport_infra",
    7: "wetland",
    8: "bareland",
    9: "water",
    10: "other",
}

TARGET_GROUPS = {
    1: "forest",
    2: "grass",
    3: "managed_grass",
    4: "agriculture",
    5: "urban_facility",
    6: "transport_infra",
    7: "wetland",
    8: "bareland",
    9: "water",
    10: "other",
}


L3_NAME_MAP = {
    "111": "단독주거시설",
    "112": "공동주거시설",
    "121": "공업시설",
    "131": "상업업무시설",
    "132": "혼합지역",
    "141": "문화체육휴양시설",
    "151": "공항",
    "152": "항만",
    "153": "철도",
    "154": "도로",
    "155": "기타 교통통신시설",
    "161": "환경기초시설",
    "162": "교육행정시설",
    "163": "기타 공공시설",
    "211": "경지정리가 된 논",
    "212": "경지정리가 안 된 논",
    "221": "경지정리가 된 밭",
    "222": "경지정리가 안 된 밭",
    "231": "시설재배지",
    "241": "과수원",
    "251": "목장양식장",
    "252": "기타재배지",
    "311": "활엽수림",
    "321": "침엽수림",
    "331": "혼효림",
    "411": "자연초지",
    "421": "골프장",
    "422": "묘지",
    "423": "기타초지",
    "511": "내륙습지",
    "521": "갯벌",
    "522": "염전",
    "611": "해변",
    "612": "강기슭",
    "613": "암벽바위",
    "621": "채광지역",
    "622": "운동장",
    "623": "기타나지",
    "711": "하천",
    "712": "호소",
    "721": "해양수",
}


def clean_code(x):
    if pd.isna(x):
        return np.nan
    return str(x).strip().replace(".0", "").zfill(3)


def landcover_group(code):
    code = clean_code(code)

    if pd.isna(code):
        return np.nan

    if code in ["311", "321", "331"]:
        return "forest"

    if code in ["411", "423"]:
        return "grass"

    if code in ["421", "422"]:
        return "managed_grass"

    if code in ["211", "212", "221", "222", "231", "241", "251", "252"]:
        return "agriculture"

    if code in ["111", "112", "121", "131", "132", "141", "161", "162", "163"]:
        return "urban_facility"

    if code in ["151", "152", "153", "154", "155"]:
        return "transport_infra"

    if code in ["511", "521", "522"]:
        return "wetland"

    if code in ["611", "612", "613", "621", "622", "623"]:
        return "bareland"

    if code in ["711", "712", "721"]:
        return "water"

    return "other"


def fuel_score(code):
    code = clean_code(code)

    if pd.isna(code):
        return np.nan

    # 산림
    if code == "321":  # 침엽수림
        return 5
    if code == "331":  # 혼효림
        return 4
    if code == "311":  # 활엽수림
        return 3

    # 초지
    if code in ["411", "423"]:
        return 4

    # 밭/과수원/기타재배지
    if code in ["221", "222", "241", "252"]:
        return 3

    # 논/시설재배지/목장
    if code in ["211", "212", "231", "251"]:
        return 2

    # 관리초지/나지
    if code in ["421", "422", "611", "612", "613", "621", "622", "623"]:
        return 2

    # 습지/수역
    if code in ["511", "521", "522", "711", "712", "721"]:
        return 0

    # 도시/교통/시설
    return 1


def human_activity_score(code):
    code = clean_code(code)

    if pd.isna(code):
        return np.nan

    # 도시/교통/시설
    if code in [
        "111", "112", "121", "131", "132", "141",
        "151", "152", "153", "154", "155",
        "161", "162", "163"
    ]:
        return 5

    # 농경지/과수원/시설재배지
    if code in ["211", "212", "221", "222", "231", "241", "251", "252"]:
        return 3

    # 관리지역
    if code in ["421", "422", "622"]:
        return 3

    # 수역/습지
    if code in ["511", "521", "522", "711", "712", "721"]:
        return 0

    # 산림/초지/나지
    return 1


def get_window_size(resolution, buffer_m):
    pixels = int(np.ceil(buffer_m / resolution))
    return pixels * 2 + 1


# =========================================================
# 2. point 기반 토지피복 피처
# =========================================================

print("\n[1] point 토지피복 피처 생성 중...")

point = pd.read_csv(POINT_LC_PATH, dtype={"L3_CODE": str})

if "pole_id" not in point.columns:
    raise ValueError("point 토지피복 파일에 pole_id 컬럼 없음")

if "L3_CODE" not in point.columns:
    raise ValueError("point 토지피복 파일에 L3_CODE 컬럼 없음")

point["L3_CODE"] = point["L3_CODE"].apply(clean_code)
point["landcover_name"] = point["L3_CODE"].map(L3_NAME_MAP)
point["landcover_group"] = point["L3_CODE"].apply(landcover_group)

point["lc_point_fuel_score"] = point["L3_CODE"].apply(fuel_score)
point["lc_point_human_activity_score"] = point["L3_CODE"].apply(human_activity_score)

point["lc_point_fuel_human_interaction"] = (
    point["lc_point_fuel_score"] * point["lc_point_human_activity_score"]
)

point["lc_point_risk_score"] = (
    point["lc_point_fuel_score"] * 0.7
    + point["lc_point_human_activity_score"] * 0.3
)

point["lc_point_is_fuel"] = point["landcover_group"].isin([
    "forest", "grass", "managed_grass", "agriculture", "bareland"
]).astype(int)

point["lc_point_is_human_activity"] = point["landcover_group"].isin([
    "urban_facility", "transport_infra", "agriculture", "managed_grass"
]).astype(int)

point["lc_point_is_water_or_wetland"] = point["landcover_group"].isin([
    "water", "wetland"
]).astype(int)

point["lc_point_is_forest"] = (point["landcover_group"] == "forest").astype(int)
point["lc_point_is_agriculture"] = (point["landcover_group"] == "agriculture").astype(int)

point["lc_point_is_urban_or_infra"] = point["landcover_group"].isin([
    "urban_facility", "transport_infra"
]).astype(int)

point_cols = [
    "pole_id",
    "L3_CODE",
    "landcover_name",
    "landcover_group",
    "lc_point_fuel_score",
    "lc_point_human_activity_score",
    "lc_point_fuel_human_interaction",
    "lc_point_risk_score",
    "lc_point_is_fuel",
    "lc_point_is_human_activity",
    "lc_point_is_water_or_wetland",
    "lc_point_is_forest",
    "lc_point_is_agriculture",
    "lc_point_is_urban_or_infra",
]

point_core = point[point_cols].drop_duplicates("pole_id").copy()

print("point_core shape:", point_core.shape)
print(point_core["landcover_group"].value_counts(dropna=False))


# =========================================================
# 3. pole 좌표 로드
# =========================================================

print("\n[2] pole 좌표 로드 중...")

pole = gpd.read_file(POLE_PATH, layer=POLE_LAYER)
pole = pole[["pole_id", "geometry"]].copy()

if pole.crs is None:
    raise ValueError("pole CRS 없음")

pole = pole.to_crs(epsg=5179)

print("pole shape:", pole.shape)
print("pole CRS:", pole.crs)


# =========================================================
# 4. landcover raster 로드
# =========================================================

print("\n[3] landcover group raster 로드 중...")

with rasterio.open(LC_RASTER) as src:
    arr = src.read(1)
    transform = src.transform
    resolution = src.res[0]
    raster_crs = src.crs

print("raster shape:", arr.shape)
print("raster CRS:", raster_crs)
print("raster resolution:", resolution)

win_size = get_window_size(resolution, BUFFER_M)
print(f"500m window size: {win_size} x {win_size}")


# =========================================================
# 5. pole 좌표를 raster row/col로 변환
# =========================================================

print("\n[4] pole 좌표 → raster index 변환 중...")

coords_x = pole.geometry.x.values
coords_y = pole.geometry.y.values

rows, cols = rowcol(transform, coords_x, coords_y)
rows = np.array(rows)
cols = np.array(cols)

valid_point = (
    (rows >= 0) & (rows < arr.shape[0]) &
    (cols >= 0) & (cols < arr.shape[1])
)

print("raster 범위 내 pole:", valid_point.sum())
print("raster 범위 밖 pole:", (~valid_point).sum())

features = pd.DataFrame({"pole_id": pole["pole_id"].values})


# =========================================================
# 6. 500m 주변 비율 계산
# =========================================================

print("\n[5] 500m 주변 토지피복 비율 계산 중...")

# nodata 제외한 유효 셀 비율 기준으로 계산
valid_mask = (arr > 0).astype(np.float32)

valid_mean = uniform_filter(
    valid_mask,
    size=win_size,
    mode="constant",
    cval=0
)

ratio_cols = []

for group_code, group_name in TARGET_GROUPS.items():
    col_name = f"lc_{group_name}_ratio_500m"
    print("  계산:", col_name)

    group_mask = (arr == group_code).astype(np.float32)

    group_mean = uniform_filter(
        group_mask,
        size=win_size,
        mode="constant",
        cval=0
    )

    ratio_arr = np.divide(
        group_mean,
        valid_mean,
        out=np.zeros_like(group_mean, dtype=np.float32),
        where=valid_mean > 0
    )

    values = np.zeros(len(pole), dtype=np.float32)
    values[valid_point] = ratio_arr[rows[valid_point], cols[valid_point]]

    features[col_name] = values
    ratio_cols.append(col_name)


# 통합 ratio
features["lc_urban_infra_ratio_500m"] = (
    features["lc_urban_facility_ratio_500m"]
    + features["lc_transport_infra_ratio_500m"]
).clip(0, 1)

features["lc_water_wetland_ratio_500m"] = (
    features["lc_water_ratio_500m"]
    + features["lc_wetland_ratio_500m"]
).clip(0, 1)

features["lc_fuel_ratio_500m"] = (
    features["lc_forest_ratio_500m"]
    + features["lc_grass_ratio_500m"]
    + features["lc_managed_grass_ratio_500m"]
    + features["lc_agriculture_ratio_500m"]
    + features["lc_bareland_ratio_500m"]
).clip(0, 1)

features["lc_human_activity_ratio_500m"] = (
    features["lc_urban_facility_ratio_500m"]
    + features["lc_transport_infra_ratio_500m"]
    + features["lc_agriculture_ratio_500m"]
    + features["lc_managed_grass_ratio_500m"]
).clip(0, 1)

features["lc_infra_ratio_500m"] = features["lc_urban_infra_ratio_500m"]
features["lc_barrier_or_water_ratio_500m"] = features["lc_water_wetland_ratio_500m"]

features["lc_fuel_human_mix_500m"] = (
    features["lc_fuel_ratio_500m"]
    * features["lc_human_activity_ratio_500m"]
)


# dominant group
dominant_base_cols = [
    "lc_forest_ratio_500m",
    "lc_grass_ratio_500m",
    "lc_managed_grass_ratio_500m",
    "lc_agriculture_ratio_500m",
    "lc_urban_facility_ratio_500m",
    "lc_transport_infra_ratio_500m",
    "lc_wetland_ratio_500m",
    "lc_bareland_ratio_500m",
    "lc_water_ratio_500m",
    "lc_other_ratio_500m",
]

col_to_group = {
    "lc_forest_ratio_500m": "forest",
    "lc_grass_ratio_500m": "grass",
    "lc_managed_grass_ratio_500m": "managed_grass",
    "lc_agriculture_ratio_500m": "agriculture",
    "lc_urban_facility_ratio_500m": "urban_facility",
    "lc_transport_infra_ratio_500m": "transport_infra",
    "lc_wetland_ratio_500m": "wetland",
    "lc_bareland_ratio_500m": "bareland",
    "lc_water_ratio_500m": "water",
    "lc_other_ratio_500m": "other",
}

features["lc_dominant_group_ratio_500m"] = features[dominant_base_cols].max(axis=1)
features["lc_dominant_group_500m"] = (
    features[dominant_base_cols]
    .idxmax(axis=1)
    .map(col_to_group)
)


# =========================================================
# 7. 가까운 토지피복까지 거리 계산
# =========================================================

print("\n[6] 가까운 토지피복까지 거리 계산 중...")

# distance_transform_edt는 True인 셀까지의 거리를 구하려면
# 대상 셀을 False, 나머지를 True로 넣는 방식으로 사용
# sampling=(y_resolution, x_resolution)

dist_targets = {
    "forest": [1],
    "fuel": [1, 2, 3, 4, 8],
    "urban_infra": [5, 6],
    "water_wetland": [7, 9],
}

for target_name, codes in dist_targets.items():
    col_name = f"lc_dist_to_{target_name}_m"
    print("  계산:", col_name)

    target_mask = np.isin(arr, codes)

    if target_mask.sum() == 0:
        print(f"    warning: {target_name} 대상 셀이 없음")
        dist_arr = np.full(arr.shape, np.nan, dtype=np.float32)
    else:
        # 대상 셀은 False, 비대상 셀은 True
        dist_arr = distance_transform_edt(
            ~target_mask,
            sampling=(abs(resolution), abs(resolution))
        ).astype(np.float32)

    values = np.full(len(pole), np.nan, dtype=np.float32)
    values[valid_point] = dist_arr[rows[valid_point], cols[valid_point]]

    features[col_name] = values


# 거리 컬럼 결측 처리
dist_cols = [
    "lc_dist_to_forest_m",
    "lc_dist_to_fuel_m",
    "lc_dist_to_urban_infra_m",
    "lc_dist_to_water_wetland_m",
]

# 범위 밖 pole은 NaN일 수 있음. 모델용으로는 큰 값으로 대체 가능.
# 일단 max+resolution으로 대체
for col in dist_cols:
    max_val = features[col].max(skipna=True)
    if pd.isna(max_val):
        features[col] = features[col].fillna(999999)
    else:
        features[col] = features[col].fillna(max_val + resolution)


# =========================================================
# 8. 최종 컬럼 정리
# =========================================================

print("\n[7] 최종 병합 및 저장 중...")

ratio_keep_cols = [
    "pole_id",

    # 주변 비율
    "lc_forest_ratio_500m",
    "lc_grass_ratio_500m",
    "lc_agriculture_ratio_500m",
    "lc_urban_infra_ratio_500m",
    "lc_bareland_ratio_500m",
    "lc_water_wetland_ratio_500m",

    # 통합 비율
    "lc_fuel_ratio_500m",
    "lc_human_activity_ratio_500m",
    "lc_infra_ratio_500m",
    "lc_barrier_or_water_ratio_500m",
    "lc_fuel_human_mix_500m",

    # dominant
    "lc_dominant_group_500m",
    "lc_dominant_group_ratio_500m",

    # 거리
    "lc_dist_to_forest_m",
    "lc_dist_to_fuel_m",
    "lc_dist_to_urban_infra_m",
    "lc_dist_to_water_wetland_m",
]

features_final = features[ratio_keep_cols].copy()

final = pole[["pole_id"]].merge(point_core, on="pole_id", how="left")
final = final.merge(features_final, on="pole_id", how="left")

# 숫자형 결측 0 처리
numeric_cols = final.select_dtypes(include=[np.number]).columns.tolist()
if "pole_id" in numeric_cols:
    numeric_cols.remove("pole_id")

final[numeric_cols] = final[numeric_cols].fillna(0)

# 문자형 결측 처리
for col in ["L3_CODE", "landcover_name", "landcover_group", "lc_dominant_group_500m"]:
    if col in final.columns:
        final[col] = final[col].fillna("unknown")

final.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

print("\n완료!")
print("저장:", OUT_PATH)
print("shape:", final.shape)

print("\n결측 확인:")
miss = final.isna().sum()
print(miss[miss > 0])

print("\n최종 컬럼 수:", len(final.columns))
print("최종 컬럼:")
print(final.columns.tolist())

print("\nlandcover_group 분포:")
print(final["landcover_group"].value_counts(dropna=False).head(20))

print("\n주변 dominant group 분포:")
print(final["lc_dominant_group_500m"].value_counts(dropna=False).head(20))