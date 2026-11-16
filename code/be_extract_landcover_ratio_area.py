from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import convolve
from lc_schema import YEAR, CLASS_NAMES, CLASS_TO_CODE, CODE_TO_CLASS, BUFFER_LIST, BUFFER_LABELS

ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
POLE_PATH = ROOT / "01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"
POLE_LAYER = "pole_meta_5179__pole_metadata"
POINT_LC_PATH = ROOT / f"01_preprocessed_data/pole_landcover_point_{2023}.csv"
LC_RASTER = ROOT / f"01_preprocessed_data/landcover_class_{2023}_90m.tif"
OUT_PATH = ROOT / f"01_preprocessed_data/pole_landcover_features_{2023}.csv"


def circular_kernel(radius_m, resolution):
    radius_px = int(np.ceil(radius_m / resolution))
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    mask = (x * resolution) ** 2 + (y * resolution) ** 2 <= radius_m ** 2
    return mask.astype(np.float32)


print("[1] point 토지피복 로드")
point = pd.read_csv(POINT_LC_PATH, dtype={"L3_CODE": str})
point_core = point[[
    "pole_id", "L3_CODE", "landcover_name", "landcover_class", "landcover_class_code"
]].drop_duplicates("pole_id").copy()
point_core["landcover_class"] = point_core["landcover_class"].fillna("unknown")
point_core["landcover_class_code"] = point_core["landcover_class_code"].fillna(0).astype("uint8")
print("point shape:", point_core.shape)

print("[2] pole 좌표 로드")
pole = gpd.read_file(POLE_PATH, layer=POLE_LAYER)
pole = pole[["pole_id", "geometry"]].copy()
if pole.crs is None:
    raise ValueError("pole CRS 없음")
pole = pole.to_crs(epsg=5179)
print("pole shape:", pole.shape)

print("[3] landcover class raster 로드")
with rasterio.open(LC_RASTER) as src:
    arr = src.read(1)
    transform = src.transform
    resolution = abs(src.res[0])
    raster_crs = src.crs

print("raster shape:", arr.shape)
print("raster CRS:", raster_crs)
print("raster resolution:", resolution)

coords_x = pole.geometry.x.values
coords_y = pole.geometry.y.values
rows, cols = rowcol(transform, coords_x, coords_y)
rows = np.array(rows)
cols = np.array(cols)
valid_point = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
print("raster 범위 내 pole:", int(valid_point.sum()))
print("raster 범위 밖 pole:", int((~valid_point).sum()))

features = pd.DataFrame({"pole_id": pole["pole_id"].values})
cell_area_m2 = resolution * resolution
valid_mask = (arr > 0).astype(np.float32)

# 반경별 / class별 ratio + area 계산
for buffer_m in BUFFER_LIST:
    label = BUFFER_LABELS[buffer_m]
    print(f"\n[4] {label} 반경 토지피복 비율/면적 계산")
    kernel = circular_kernel(buffer_m, resolution)

    valid_count = convolve(valid_mask, kernel, mode="constant", cval=0.0)
    valid_area = valid_count * cell_area_m2

    valid_area_values = np.zeros(len(pole), dtype=np.float32)
    valid_area_values[valid_point] = valid_area[rows[valid_point], cols[valid_point]]
    features[f"lc_valid_area_m2_{label}"] = valid_area_values

    for class_name in CLASS_NAMES:
        class_code = CLASS_TO_CODE[class_name]
        print("  계산:", class_name, label)
        class_mask = (arr == class_code).astype(np.float32)
        class_count = convolve(class_mask, kernel, mode="constant", cval=0.0)
        class_area = class_count * cell_area_m2

        area_values = np.zeros(len(pole), dtype=np.float32)
        area_values[valid_point] = class_area[rows[valid_point], cols[valid_point]]
        features[f"lc_{class_name}_area_m2_{label}"] = area_values

        ratio_values = np.zeros(len(pole), dtype=np.float32)
        ratio_values = np.divide(
            area_values,
            valid_area_values,
            out=np.zeros_like(area_values, dtype=np.float32),
            where=valid_area_values > 0
        )
        features[f"lc_{class_name}_ratio_{label}"] = ratio_values

    # pole이 속한 class의 면적/비율만 따로 뽑기
    tmp = features[["pole_id"]].merge(
        point_core[["pole_id", "landcover_class", "landcover_class_code"]],
        on="pole_id", how="left"
    )
    tmp["landcover_class"] = tmp["landcover_class"].fillna("unknown")

    point_area = np.zeros(len(tmp), dtype=np.float32)
    point_ratio = np.zeros(len(tmp), dtype=np.float32)

    for class_name in CLASS_NAMES:
        idx = tmp["landcover_class"].values == class_name
        if idx.sum() == 0:
            continue
        point_area[idx] = features.loc[idx, f"lc_{class_name}_area_m2_{label}"].values
        point_ratio[idx] = features.loc[idx, f"lc_{class_name}_ratio_{label}"].values

    features[f"lc_point_class_area_m2_{label}"] = point_area
    features[f"lc_point_class_ratio_{label}"] = point_ratio

    # dominant class
    ratio_cols = [f"lc_{name}_ratio_{label}" for name in CLASS_NAMES]
    ratio_matrix = features[ratio_cols]
    features[f"lc_dominant_class_ratio_{label}"] = ratio_matrix.max(axis=1)
    dominant_col = ratio_matrix.idxmax(axis=1)
    features[f"lc_dominant_class_{label}"] = dominant_col.str.replace(f"lc_", "", regex=False).str.replace(f"_ratio_{label}", "", regex=False)

print("\n[5] 최종 병합 및 저장")
final = pole[["pole_id"]].merge(point_core, on="pole_id", how="left")
final = final.merge(features, on="pole_id", how="left")

for col in ["L3_CODE", "landcover_name", "landcover_class"]:
    if col in final.columns:
        final[col] = final[col].fillna("unknown")

num_cols = final.select_dtypes(include=[np.number]).columns.tolist()
if "pole_id" in num_cols:
    num_cols.remove("pole_id")
final[num_cols] = final[num_cols].fillna(0)

final.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print("완료:", OUT_PATH)
print("shape:", final.shape)
print("컬럼 수:", len(final.columns))
print("point class 분포:")
print(final["landcover_class"].value_counts(dropna=False).head(30))
