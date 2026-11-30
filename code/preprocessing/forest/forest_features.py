# =========================================================
# fast_forest_features_from_im5000.py
# 임상도(1:5,000) 기반 pole 산림구조 피쳐 추출 - 속도 개선 버전
# 여러 개 shp 파일 동시 입력 가능 버전
# =========================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd

from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.signal import fftconvolve
from scipy.ndimage import maximum_filter, distance_transform_edt

warnings.filterwarnings("ignore")

BASE_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")

POLE_PATH = BASE_DIR / "01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"

FOREST_VERSION = "2025"

FOREST_PATHS = [
    Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/2025_임상도/2025_1.shp"),
    Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/2025_임상도/2025_2.shp"),
]


OUT_DIR = BASE_DIR / "01_preprocessed_data/forest_features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / f"pole_forest_features_{FOREST_VERSION}.csv"

TARGET_CRS = "EPSG:5179"

PIXEL_SIZE = 200

RADII = [500, 1000, 3000, 5000]

POINT_CHUNK_SIZE = 300_000

def find_col(gdf, candidates, required=True):
    cols_upper = {c.upper(): c for c in gdf.columns}

    for cand in candidates:
        if cand.upper() in cols_upper:
            return cols_upper[cand.upper()]

    if required:
        raise ValueError(
            f"필수 컬럼 못 찾음: {candidates}\n현재 컬럼: {list(gdf.columns)}"
        )

    return None


def clean_code_series(s):
    return (
        s.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
    )


def to_numeric_code(s):
    return pd.to_numeric(clean_code_series(s), errors="coerce")


def density_score_from_code(s):
    ss = clean_code_series(s).str.upper()
    return ss.map({"A": 1, "B": 2, "C": 3}).astype(float)


def height_mid_from_code(s):
    """
    임분고코드:
    0 = 1m 미만 -> 0.5
    2 = 1~3m -> 2
    4 = 3~5m -> 4
    ...
    40 = 39m 이상 -> 40으로 처리
    """
    x = to_numeric_code(s).astype(float)
    x = x.where(x != 0, 0.5)
    return x


def read_pole(path):
    path = Path(path)

    if path.suffix.lower() in [".gpkg", ".shp", ".geojson"]:
        pole = gpd.read_file(path)

    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")

        lon_col = None
        lat_col = None

        for c in ["lon", "longitude", "x", "경도", "LON", "LONGITUDE"]:
            if c in df.columns:
                lon_col = c
                break

        for c in ["lat", "latitude", "y", "위도", "LAT", "LATITUDE"]:
            if c in df.columns:
                lat_col = c
                break

        if lon_col is None or lat_col is None:
            raise ValueError("csv에서 lon/lat 컬럼 못 찾음")

        pole = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
            crs="EPSG:4326"
        )

    else:
        raise ValueError(f"지원 안 하는 pole 파일 형식: {path.suffix}")

    if pole.crs is None:
        raise ValueError("pole CRS 없음")

    pole = pole.to_crs(TARGET_CRS)

    if "pole_id" not in pole.columns:
        pole["pole_id"] = np.arange(len(pole), dtype=np.int64)

    return pole[["pole_id", "geometry"]].copy()


def circular_kernel(radius_m, pixel_size):
    r_pix = int(np.ceil(radius_m / pixel_size))
    y, x = np.ogrid[-r_pix:r_pix + 1, -r_pix:r_pix + 1]
    mask = (x * x + y * y) <= r_pix * r_pix
    return mask.astype(np.float32)


def sample_raster_at_points(arr, xs, ys, transform, nodata=np.nan):
    x0 = transform.c
    y0 = transform.f
    px = transform.a
    py = -transform.e

    cols = ((xs - x0) / px).astype(int)
    rows = ((y0 - ys) / py).astype(int)

    out = np.full(len(xs), nodata, dtype=np.float32)

    valid = (
        (rows >= 0) &
        (rows < arr.shape[0]) &
        (cols >= 0) &
        (cols < arr.shape[1])
    )

    out[valid] = arr[rows[valid], cols[valid]]
    return out


def rasterize_col(gdf, col, out_shape, transform, fill=0, dtype="float32"):
    shapes = (
        (geom, val)
        for geom, val in zip(gdf.geometry.values, gdf[col].values)
        if geom is not None and not geom.is_empty and pd.notna(val)
    )

    arr = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=fill,
        all_touched=False,
        dtype=dtype
    )

    return arr


def circular_ratio(mask_arr, kernel):
    total = float(kernel.sum())
    return (
        fftconvolve(mask_arr.astype(np.float32), kernel, mode="same") / total
    ).astype(np.float32)


def circular_mean(value_arr, valid_arr, kernel):
    value_arr = value_arr.astype(np.float32)
    valid_arr = valid_arr.astype(np.float32)

    numerator = fftconvolve(value_arr * valid_arr, kernel, mode="same")
    denominator = fftconvolve(valid_arr, kernel, mode="same")

    return (
        numerator / np.where(denominator == 0, np.nan, denominator)
    ).astype(np.float32)


def circular_max(value_arr, valid_arr, kernel):
    footprint = kernel.astype(bool)

    temp = value_arr.astype(np.float32).copy()
    temp[valid_arr == 0] = -9999

    out = maximum_filter(temp, footprint=footprint, mode="constant", cval=-9999)
    out[out <= -9990] = np.nan

    return out.astype(np.float32)


def nearest_distance_from_mask(mask_arr, pixel_size):
    target_zero = np.where(mask_arr == 1, 0, 1).astype(np.uint8)
    return (distance_transform_edt(target_zero) * pixel_size).astype(np.float32)

print("pole 로드")
pole = read_pole(POLE_PATH)
print("pole rows:", len(pole))


print("\n▶ 임상도 shp 확인")

print("입력 shp 개수:", len(FOREST_PATHS))
for p in FOREST_PATHS:
    print(" -", p)

if len(FOREST_PATHS) == 0:
    raise FileNotFoundError("FOREST_PATHS가 비어 있음. 임상도 shp 경로 확인 필요.")

for p in FOREST_PATHS:
    if not p.exists():
        raise FileNotFoundError(f"임상도 파일 없음: {p}")


print("\n▶ 임상도 로드")

forest_list = []

for path in FOREST_PATHS:
    print("  load:", path.name)

    gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError(f"임상도 CRS 없음. 원본 CRS 확인 필요: {path}")

    gdf = gdf.to_crs(TARGET_CRS)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

    # 어느 shp에서 왔는지 기록
    gdf["source_file"] = path.name

    forest_list.append(gdf)

forest = pd.concat(forest_list, ignore_index=True)
forest = gpd.GeoDataFrame(forest, geometry="geometry", crs=TARGET_CRS)

print("forest rows:", len(forest))
print("forest columns:", list(forest.columns))

COL_STORUNST = find_col(forest, ["STORUNST_CD", "STORUNST", "STORUNST_C"])
COL_FROR     = find_col(forest, ["FROR_CD", "FROR"])
COL_KOFTR    = find_col(forest, ["KOFTR_GROU_CD", "KOFTR_GROU", "KOFTR_GRO", "KOFTR_CD", "KOFTR"])
COL_DMCLS    = find_col(forest, ["DMCLS_CD", "DMCLS"])
COL_AGCLS    = find_col(forest, ["AGCLS_CD", "AGCLS"])
COL_DNST     = find_col(forest, ["DNST_CD", "DNST"])
COL_HEIGHT   = find_col(forest, ["HEIGT_CD", "HEIGT", "HEIGHT_CD", "HEIGHT"])

print("\n▶ 사용 컬럼")
print("입목존재:", COL_STORUNST)
print("임종:", COL_FROR)
print("수종그룹:", COL_KOFTR)
print("경급:", COL_DMCLS)
print("영급:", COL_AGCLS)
print("밀도:", COL_DNST)
print("임분고:", COL_HEIGHT)

print("\n▶ 속성 정리")

forest_model = gpd.GeoDataFrame(
    {
        "storunst_cd": clean_code_series(forest[COL_STORUNST]),
        "fror_cd": clean_code_series(forest[COL_FROR]),
        "koftr_grou_cd": clean_code_series(forest[COL_KOFTR]),
        "dmcls_cd": clean_code_series(forest[COL_DMCLS]),
        "agcls_cd": clean_code_series(forest[COL_AGCLS]),
        "dnst_cd": clean_code_series(forest[COL_DNST]),
        "heigt_cd": clean_code_series(forest[COL_HEIGHT]),
        "geometry": forest.geometry.values
    },
    crs=TARGET_CRS
)

forest_model["is_stocked_forest"] = (
    forest_model["storunst_cd"] == "1"
).astype(np.uint8)

forest_model["is_artificial_forest"] = (
    forest_model["fror_cd"] == "1"
).astype(np.uint8)

forest_model["is_natural_forest"] = (
    forest_model["fror_cd"] == "2"
).astype(np.uint8)

forest_model["age_class"] = to_numeric_code(
    forest_model["agcls_cd"]
).astype(float)

forest_model["diameter_class"] = to_numeric_code(
    forest_model["dmcls_cd"]
).astype(float)

forest_model["density_score"] = density_score_from_code(
    forest_model["dnst_cd"]
)

forest_model["height_mid_m"] = height_mid_from_code(
    forest_model["heigt_cd"]
)

forest_model["is_old_forest"] = (
    forest_model["age_class"] >= 5
).astype(np.uint8)

forest_model["is_large_diameter_forest"] = (
    forest_model["diameter_class"] >= 2
).astype(np.uint8)

forest_model["is_high_density_forest"] = (
    forest_model["density_score"] >= 3
).astype(np.uint8)

forest_model["is_tall_forest"] = (
    forest_model["height_mid_m"] >= 15
).astype(np.uint8)

# 수종그룹코드:
# 11 소나무, 12 잣나무, 13 낙엽송, 14 리기다소나무, 15 곰솔
pine_like_codes = {"11", "12", "13", "14", "15"}

forest_model["is_pine_group"] = (
    forest_model["koftr_grou_cd"].isin(pine_like_codes)
).astype(np.uint8)

print("\n▶ point spatial join")

point_cols = [
    "storunst_cd",
    "fror_cd",
    "koftr_grou_cd",
    "dmcls_cd",
    "agcls_cd",
    "dnst_cd",
    "heigt_cd",
    "age_class",
    "diameter_class",
    "density_score",
    "height_mid_m",
    "is_stocked_forest",
    "is_artificial_forest",
    "is_natural_forest",
    "is_old_forest",
    "is_large_diameter_forest",
    "is_high_density_forest",
    "is_tall_forest",
    "is_pine_group",
    "geometry"
]

forest_point = forest_model[point_cols].copy()

point_parts = []

for start in range(0, len(pole), POINT_CHUNK_SIZE):
    end = min(start + POINT_CHUNK_SIZE, len(pole))
    print(f"  join {start:,} ~ {end:,}")

    chunk = pole.iloc[start:end].copy()

    joined = gpd.sjoin(
        chunk,
        forest_point,
        how="left",
        predicate="within"
    )

    # 겹치는 polygon 때문에 중복되면 첫 번째만 사용
    joined = joined.sort_values("pole_id").drop_duplicates("pole_id")
    joined = joined.drop(columns=["index_right", "geometry"], errors="ignore")

    point_parts.append(joined)

point_feat = pd.concat(point_parts, ignore_index=True)

rename_dict = {
    c: f"forest_{c}_point"
    for c in point_feat.columns
    if c != "pole_id"
}

point_feat = point_feat.rename(columns=rename_dict)

print("point feature:", point_feat.shape)

print("\n▶ raster grid 생성")

max_r = max(RADII)

minx, miny, maxx, maxy = pole.total_bounds
minx -= max_r + PIXEL_SIZE
miny -= max_r + PIXEL_SIZE
maxx += max_r + PIXEL_SIZE
maxy += max_r + PIXEL_SIZE

width = int(np.ceil((maxx - minx) / PIXEL_SIZE))
height = int(np.ceil((maxy - miny) / PIXEL_SIZE))

transform = from_origin(minx, maxy, PIXEL_SIZE, PIXEL_SIZE)
out_shape = (height, width)

print("raster size:", height, "x", width)
print("pixel size:", PIXEL_SIZE)


print("\n▶ bbox 필터")
# gpd.clip 대신 bbox 인덱싱만 사용
forest_clip = forest_model.cx[minx:maxx, miny:maxy].copy()

print("forest clipped rows:", len(forest_clip))

if len(forest_clip) == 0:
    raise ValueError("bbox 필터 후 임상도 polygon이 0개임. CRS나 경로 확인 필요.")

print("\n▶ rasterize 시작")

print("  stocked")
ras_stocked = rasterize_col(
    forest_clip,
    "is_stocked_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  artificial")
ras_artificial = rasterize_col(
    forest_clip,
    "is_artificial_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  natural")
ras_natural = rasterize_col(
    forest_clip,
    "is_natural_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  old")
ras_old = rasterize_col(
    forest_clip,
    "is_old_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  large diameter")
ras_large = rasterize_col(
    forest_clip,
    "is_large_diameter_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  high density")
ras_high_density = rasterize_col(
    forest_clip,
    "is_high_density_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  tall")
ras_tall = rasterize_col(
    forest_clip,
    "is_tall_forest",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  pine")
ras_pine = rasterize_col(
    forest_clip,
    "is_pine_group",
    out_shape,
    transform,
    fill=0,
    dtype="uint8"
)

print("  age")
ras_age = rasterize_col(
    forest_clip,
    "age_class",
    out_shape,
    transform,
    fill=0,
    dtype="float32"
)

print("  diameter")
ras_diameter = rasterize_col(
    forest_clip,
    "diameter_class",
    out_shape,
    transform,
    fill=0,
    dtype="float32"
)

print("  density")
ras_density = rasterize_col(
    forest_clip,
    "density_score",
    out_shape,
    transform,
    fill=0,
    dtype="float32"
)

print("  height")
ras_height = rasterize_col(
    forest_clip,
    "height_mid_m",
    out_shape,
    transform,
    fill=0,
    dtype="float32"
)

print("rasterize 완료")

print("\n▶ buffer feature")

xs = pole.geometry.x.to_numpy()
ys = pole.geometry.y.to_numpy()

buffer_feat = pd.DataFrame({"pole_id": pole["pole_id"].to_numpy()})

ratio_rasters = {
    "stocked_forest": ras_stocked,
    "artificial_forest": ras_artificial,
    "natural_forest": ras_natural,
    "old_forest": ras_old,
    "large_diameter_forest": ras_large,
    "high_density_forest": ras_high_density,
    "tall_forest": ras_tall,
    "pine_group": ras_pine,
}

numeric_rasters = {
    "forest_age_class": ras_age,
    "forest_diameter_class": ras_diameter,
    "forest_density_score": ras_density,
    "forest_height_mid_m": ras_height,
}

for r in RADII:
    print(f"  radius {r}m")

    kernel = circular_kernel(r, PIXEL_SIZE)

    # 비율형
    for name, arr in ratio_rasters.items():
        ratio_arr = circular_ratio(arr, kernel)

        buffer_feat[f"{name}_ratio_{r}m"] = sample_raster_at_points(
            ratio_arr,
            xs,
            ys,
            transform
        )

    # 평균/최대형
    for name, arr in numeric_rasters.items():
        mean_arr = circular_mean(arr, ras_stocked, kernel)
        max_arr = circular_max(arr, ras_stocked, kernel)

        buffer_feat[f"{name}_mean_{r}m"] = sample_raster_at_points(
            mean_arr,
            xs,
            ys,
            transform
        )

        buffer_feat[f"{name}_max_{r}m"] = sample_raster_at_points(
            max_arr,
            xs,
            ys,
            transform
        )


# =========================================================
# 9. nearest distance
# =========================================================

print("\n▶ nearest distance")

nearest_feat = pd.DataFrame({"pole_id": pole["pole_id"].to_numpy()})

nearest_masks = {
    "stocked_forest": ras_stocked,
    "old_forest": ras_old,
    "large_diameter_forest": ras_large,
    "high_density_forest": ras_high_density,
    "tall_forest": ras_tall,
    "pine_group": ras_pine,
}

for name, mask in nearest_masks.items():
    print(f"  nearest {name}")

    if mask.sum() == 0:
        nearest_feat[f"nearest_{name}_dist_m"] = np.nan
        continue

    dist_arr = nearest_distance_from_mask(mask, PIXEL_SIZE)

    nearest_feat[f"nearest_{name}_dist_m"] = sample_raster_at_points(
        dist_arr,
        xs,
        ys,
        transform
    )

print("\n▶ merge")

out = pd.DataFrame({"pole_id": pole["pole_id"].to_numpy()})

out = out.merge(point_feat, on="pole_id", how="left")
out = out.merge(buffer_feat, on="pole_id", how="left")
out = out.merge(nearest_feat, on="pole_id", how="left")

# ratio 결측은 0 처리
ratio_cols = [c for c in out.columns if "_ratio_" in c]
out[ratio_cols] = out[ratio_cols].fillna(0)

print("final shape:", out.shape)
print("save:", OUT_PATH)

out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

print("\n✅ 완료")