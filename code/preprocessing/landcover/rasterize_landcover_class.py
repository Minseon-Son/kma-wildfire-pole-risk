import zipfile
import tempfile
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from tqdm import tqdm
from lc_schema import YEAR, landcover_class_code

ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
ZIP_DIR = ROOT / f"00_raw/토지피복_{YEAR}_세분류"
TEMPLATE_RASTER = ROOT / "01_preprocessed_data/terrain/aspect.tif"
OUT_RASTER = ROOT / f"01_preprocessed_data/landcover_class_{YEAR}_90m.tif"

print("template raster 읽는 중...")
with rasterio.open(TEMPLATE_RASTER) as src:
    profile = src.profile.copy()
    template_crs = src.crs
    template_transform = src.transform
    template_width = src.width
    template_height = src.height
    template_bounds = src.bounds

profile.update(dtype="uint8", count=1, nodata=0, compress="lzw", tiled=True, blockxsize=256, blockysize=256)

with rasterio.open(OUT_RASTER, "w", **profile) as dst:
    dst.write(np.zeros((template_height, template_width), dtype=np.uint8), 1)

print("빈 output raster 생성 완료:", OUT_RASTER)

zips = sorted(ZIP_DIR.glob("*.zip"))
print("zip 개수:", len(zips))

with rasterio.open(OUT_RASTER, "r+") as dst:
    for zip_path in tqdm(zips):
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = Path(tmpdir)
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmpdir)

                shps = list(tmpdir.rglob("*.shp"))
                for shp in shps:
                    try:
                        lc = gpd.read_file(shp)
                        if len(lc) == 0 or lc.crs is None or "L3_CODE" not in lc.columns:
                            continue

                        lc = lc[["L3_CODE", "geometry"]].copy()
                        lc = lc.to_crs(template_crs)
                        lc["class_code"] = lc["L3_CODE"].apply(landcover_class_code).astype("uint8")
                        lc["geometry"] = lc.geometry.buffer(0)
                        lc = lc[~lc.geometry.is_empty & lc.geometry.notna()].copy()
                        if len(lc) == 0:
                            continue

                        minx, miny, maxx, maxy = lc.total_bounds
                        if maxx < template_bounds.left or minx > template_bounds.right or maxy < template_bounds.bottom or miny > template_bounds.top:
                            continue

                        win = from_bounds(minx, miny, maxx, maxy, transform=template_transform).round_offsets().round_lengths()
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
                        shapes = [(geom, int(code)) for geom, code in zip(lc.geometry, lc["class_code"]) if geom is not None and not geom.is_empty]
                        if len(shapes) == 0:
                            continue

                        burned = rasterize(shapes=shapes, out_shape=(height, width), transform=win_transform, fill=0, dtype="uint8", all_touched=True)
                        old = dst.read(1, window=win)
                        new = np.where(burned > 0, burned, old).astype("uint8")
                        dst.write(new, 1, window=win)

                    except Exception as e:
                        print("shp 처리 실패:", shp.name, e)
                        continue
        except Exception as e:
            print("zip 처리 실패:", zip_path.name, e)
            continue

print("완료:", OUT_RASTER)
