import zipfile
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from tqdm import tqdm


# =========================================================
# 경로 설정
# =========================================================

ZIP_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/토지피복_2023_세분류")

# 지형 raster 중 하나를 template으로 사용
# aspect.tif와 같은 extent / resolution / transform으로 토지피복 raster 생성
TEMPLATE_RASTER = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/terrain/aspect.tif"

OUT_RASTER = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/landcover_group_2023_90m.tif"


# =========================================================
# L3_CODE → group code
# =========================================================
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

GROUP_NAME = {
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


def clean_code(x):
    if x is None:
        return None
    return str(x).strip().replace(".0", "").zfill(3)


def l3_to_group_code(code):
    code = clean_code(code)

    if code is None:
        return 10

    if code in ["311", "321", "331"]:
        return 1  # forest

    if code in ["411", "423"]:
        return 2  # grass

    if code in ["421", "422"]:
        return 3  # managed_grass

    if code in ["211", "212", "221", "222", "231", "241", "251", "252"]:
        return 4  # agriculture

    if code in ["111", "112", "121", "131", "132", "141", "161", "162", "163"]:
        return 5  # urban_facility

    if code in ["151", "152", "153", "154", "155"]:
        return 6  # transport_infra

    if code in ["511", "521", "522"]:
        return 7  # wetland

    if code in ["611", "612", "613", "621", "622", "623"]:
        return 8  # bareland

    if code in ["711", "712", "721"]:
        return 9  # water

    return 10  # other


# =========================================================
# output raster 생성
# =========================================================

print("template raster 읽는 중...")

with rasterio.open(TEMPLATE_RASTER) as src:
    profile = src.profile.copy()
    template_crs = src.crs
    template_transform = src.transform
    template_width = src.width
    template_height = src.height
    template_bounds = src.bounds

print("template CRS:", template_crs)
print("template shape:", template_height, template_width)
print("template resolution:", profile["transform"].a, abs(profile["transform"].e))

profile.update(
    dtype="uint8",
    count=1,
    nodata=0,
    compress="lzw",
    tiled=True,
    blockxsize=256,
    blockysize=256,
)

# 빈 raster 생성
with rasterio.open(OUT_RASTER, "w", **profile) as dst:
    dst.write(np.zeros((template_height, template_width), dtype=np.uint8), 1)

print("빈 output raster 생성 완료:", OUT_RASTER)


# =========================================================
# zip 하나씩 읽어서 window 단위 rasterize
# =========================================================

zips = sorted(ZIP_DIR.glob("*.zip"))
print("zip 개수:", len(zips))

with rasterio.open(OUT_RASTER, "r+") as dst:
    for i, zip_path in enumerate(tqdm(zips), 1):
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = Path(tmpdir)

                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmpdir)

                shps = list(tmpdir.rglob("*.shp"))

                if len(shps) == 0:
                    continue

                for shp in shps:
                    try:
                        lc = gpd.read_file(shp)

                        if len(lc) == 0:
                            continue

                        if lc.crs is None:
                            print("CRS 없음:", shp.name)
                            continue

                        if "L3_CODE" not in lc.columns:
                            print("L3_CODE 없음:", shp.name, lc.columns.tolist())
                            continue

                        lc = lc[["L3_CODE", "geometry"]].copy()
                        lc = lc.to_crs(template_crs)

                        lc["group_code"] = lc["L3_CODE"].apply(l3_to_group_code).astype("uint8")

                        # invalid geometry 정리
                        lc["geometry"] = lc.geometry.buffer(0)
                        lc = lc[~lc.geometry.is_empty & lc.geometry.notna()].copy()

                        if len(lc) == 0:
                            continue

                        minx, miny, maxx, maxy = lc.total_bounds

                        # template 범위 밖이면 skip
                        if (
                            maxx < template_bounds.left or
                            minx > template_bounds.right or
                            maxy < template_bounds.bottom or
                            miny > template_bounds.top
                        ):
                            continue

                        # raster window 계산
                        win = from_bounds(
                            minx, miny, maxx, maxy,
                            transform=template_transform
                        ).round_offsets().round_lengths()

                        # window를 raster 범위 안으로 제한
                        row_off = max(0, int(win.row_off))
                        col_off = max(0, int(win.col_off))
                        row_max = min(template_height, int(win.row_off + win.height))
                        col_max = min(template_width, int(win.col_off + win.width))

                        height = row_max - row_off
                        width = col_max - col_off

                        if height <= 0 or width <= 0:
                            continue

                        win = rasterio.windows.Window(col_off, row_off, width, height)
                        win_transform = dst.window_transform(win)

                        shapes = [
                            (geom, int(code))
                            for geom, code in zip(lc.geometry, lc["group_code"])
                            if geom is not None and not geom.is_empty
                        ]

                        if len(shapes) == 0:
                            continue

                        burned = rasterize(
                            shapes=shapes,
                            out_shape=(height, width),
                            transform=win_transform,
                            fill=0,
                            dtype="uint8",
                            all_touched=True,
                        )

                        # 기존 값 읽고, burned 값 있는 곳만 덮어쓰기
                        old = dst.read(1, window=win)
                        new = np.where(burned > 0, burned, old).astype("uint8")

                        dst.write(new, 1, window=win)

                    except Exception as e:
                        print("shp 처리 실패:", shp.name, e)
                        continue

        except Exception as e:
            print("zip 처리 실패:", zip_path.name, e)
            continue

print("\n완료!")
print("저장:", OUT_RASTER)