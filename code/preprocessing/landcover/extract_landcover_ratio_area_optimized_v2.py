from pathlib import Path
import gc
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import convolve
from lc_schema import YEAR, CLASS_NAMES, CLASS_TO_CODE, BUFFER_LIST, BUFFER_LABELS

# =========================================================
# 0. 경로 설정
# =========================================================
ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
POLE_PATH = ROOT / "01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"
POLE_LAYER = "pole_meta_5179__pole_metadata"
POINT_LC_PATH = ROOT / f"01_preprocessed_data/pole_landcover_point_{YEAR}.csv"
LC_RASTER = ROOT / f"01_preprocessed_data/landcover_class_{YEAR}_90m.tif"
OUT_PATH = ROOT / f"01_preprocessed_data/pole_landcover_features_{YEAR}.csv"


def circular_kernel(radius_m, resolution):
    """반경 m 원형 kernel. 기존 코드와 같은 방식."""
    radius_px = int(np.ceil(radius_m / resolution))
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    mask = (x * resolution) ** 2 + (y * resolution) ** 2 <= radius_m ** 2
    return mask.astype(np.float32)


def extract_at_poles(raster_arr, rows, cols, valid_point, n_poles, dtype=np.float32):
    """raster 계산 결과에서 pole 위치 값만 빠르게 추출."""
    values = np.zeros(n_poles, dtype=dtype)
    values[valid_point] = raster_arr[rows[valid_point], cols[valid_point]]
    return values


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

n_poles = len(pole)

# pole 순서에 맞춰 point 토지피복 class code 배열 미리 생성
# 기존 코드처럼 pole_id 기준으로 merge해서 순서 정렬
point_aligned = pole[["pole_id"]].merge(
    point_core[["pole_id", "landcover_class_code"]],
    on="pole_id", how="left"
)
point_class_code = point_aligned["landcover_class_code"].fillna(0).astype("uint8").to_numpy()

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
rows = np.asarray(rows)
cols = np.asarray(cols)
valid_point = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
print("raster 범위 내 pole:", int(valid_point.sum()))
print("raster 범위 밖 pole:", int((~valid_point).sum()))

cell_area_m2 = np.float32(resolution * resolution)
valid_mask = (arr > 0).astype(np.float32)

# =========================================================
# 핵심 최적화
# - features[col] = ... 반복 금지
# - 모든 컬럼을 dict에 모은 뒤 마지막에 DataFrame 한 번 생성
# - point class / dominant도 numpy 배열 기반으로 계산
# =========================================================
feature_dict = {"pole_id": pole["pole_id"].to_numpy()}

# 실제 raster에 존재하는 class만 계산해도 됨.
# 단, 최종 컬럼 구조를 일정하게 유지하려고 존재하지 않는 class는 0 배열을 넣음.
unique_codes = set(np.unique(arr[arr > 0]).astype(int).tolist())
zero_float = np.zeros(n_poles, dtype=np.float32)

for buffer_m in BUFFER_LIST:
    label = BUFFER_LABELS[buffer_m]
    print(f"\n[4] {label} 반경 토지피복 비율/면적 계산")

    kernel = circular_kernel(buffer_m, resolution)

    # 유효 토지피복 셀 수 / 면적
    valid_count = convolve(valid_mask, kernel, mode="constant", cval=0.0)
    valid_area = valid_count * cell_area_m2
    valid_area_values = extract_at_poles(
        valid_area, rows, cols, valid_point, n_poles, dtype=np.float32
    )
    feature_dict[f"lc_valid_area_m2_{label}"] = valid_area_values

    # dominant 계산용: 현재 반경의 class ratio들을 matrix로 모음
    ratio_arrays = []
    ratio_col_names = []

    # point가 속한 class 면적/비율
    point_area = np.zeros(n_poles, dtype=np.float32)
    point_ratio = np.zeros(n_poles, dtype=np.float32)

    for class_name in CLASS_NAMES:
        class_code = int(CLASS_TO_CODE[class_name])
        print("  계산:", class_name, label)

        area_col = f"lc_{class_name}_area_m2_{label}"
        ratio_col = f"lc_{class_name}_ratio_{label}"

        if class_code not in unique_codes:
            # 해당 class가 raster 전체에 없으면 계산 스킵하고 0 처리
            area_values = zero_float.copy()
            ratio_values = zero_float.copy()
        else:
            class_mask = (arr == class_code).astype(np.float32)
            class_count = convolve(class_mask, kernel, mode="constant", cval=0.0)
            class_area = class_count * cell_area_m2

            area_values = extract_at_poles(
                class_area, rows, cols, valid_point, n_poles, dtype=np.float32
            )
            ratio_values = np.divide(
                area_values,
                valid_area_values,
                out=np.zeros_like(area_values, dtype=np.float32),
                where=valid_area_values > 0
            )

            # 큰 중간배열 바로 해제
            del class_mask, class_count, class_area

        feature_dict[area_col] = area_values
        feature_dict[ratio_col] = ratio_values

        ratio_arrays.append(ratio_values)
        ratio_col_names.append(class_name)

        idx = point_class_code == class_code
        if idx.any():
            point_area[idx] = area_values[idx]
            point_ratio[idx] = ratio_values[idx]

    feature_dict[f"lc_point_class_area_m2_{label}"] = point_area
    feature_dict[f"lc_point_class_ratio_{label}"] = point_ratio

    # dominant class: ratio matrix에서 행별 max/argmax
    # shape = (n_poles, n_classes)
    ratio_matrix = np.column_stack(ratio_arrays).astype(np.float32, copy=False)
    max_idx = ratio_matrix.argmax(axis=1)
    dominant_ratio = ratio_matrix[np.arange(n_poles), max_idx].astype(np.float32)
    dominant_class = np.asarray(ratio_col_names, dtype=object)[max_idx]

    # 유효면적이 0이면 dominant 의미 없으므로 unknown 처리
    dominant_class = dominant_class.astype(object)
    dominant_class[valid_area_values <= 0] = "unknown"
    dominant_ratio[valid_area_values <= 0] = 0

    feature_dict[f"lc_dominant_class_ratio_{label}"] = dominant_ratio
    feature_dict[f"lc_dominant_class_{label}"] = dominant_class

    # 메모리 정리
    del kernel, valid_count, valid_area, ratio_arrays, ratio_matrix
    gc.collect()

print("\n[5] 최종 병합 및 저장")

# dict -> DataFrame 한 번에 생성: fragmentation warning 제거
features = pd.DataFrame(feature_dict)

# 혹시 내부 메모리 조각 방지용 copy
features = features.copy()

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
