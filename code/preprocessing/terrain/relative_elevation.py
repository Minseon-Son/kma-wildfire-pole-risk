import os
import glob
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

base = os.path.expanduser("~/Downloads/deeplearning_project")

# gangwon_dem.vrt 자동 찾기
candidates = glob.glob(f"{base}/**/gangwon_dem.vrt", recursive=True)

if not candidates:
    raise FileNotFoundError(
        "gangwon_dem.vrt를 못 찾음. 터미널에서 확인:\n"
        "find ~/Downloads/deeplearning_project -name 'gangwon_dem.vrt'"
    )

dem_path = candidates[0]

out_dir = f"{base}/02_processed"
os.makedirs(out_dir, exist_ok=True)

mean_path = f"{out_dir}/dem_mean_500m.tif"
rel_path = f"{out_dir}/terrain_relative_elevation_500m.tif"

print(f"[DEM] {dem_path}", flush=True)

# DEM 해상도가 90m면 7x7 ≈ 630m 주변 평균
# 30m DEM이면 17x17 ≈ 510m에 가까움
kernel_size = 7

with rasterio.open(dem_path) as src:
    dem = src.read(1).astype("float32")
    profile = src.profile.copy()
    nodata = src.nodata

    print(f"[READ] DEM shape: {dem.shape}", flush=True)
    print(f"[INFO] nodata: {nodata}", flush=True)

    if nodata is not None:
        dem = np.where(dem == nodata, np.nan, dem)

    valid = np.isfinite(dem).astype("float32")
    dem_filled = np.where(np.isfinite(dem), dem, 0).astype("float32")

    print("[CALC] focal mean...", flush=True)

    sum_dem = uniform_filter(
        dem_filled,
        size=kernel_size,
        mode="nearest"
    ) * (kernel_size ** 2)

    count_dem = uniform_filter(
        valid,
        size=kernel_size,
        mode="nearest"
    ) * (kernel_size ** 2)

    dem_mean = np.where(count_dem > 0, sum_dem / count_dem, np.nan).astype("float32")
    rel_elev = (dem - dem_mean).astype("float32")

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=-9999,
        compress="lzw"
    )

    dem_mean_out = np.where(np.isfinite(dem_mean), dem_mean, -9999).astype("float32")
    rel_out = np.where(np.isfinite(rel_elev), rel_elev, -9999).astype("float32")

    print("[SAVE] dem_mean_500m.tif", flush=True)
    with rasterio.open(mean_path, "w", **profile) as dst:
        dst.write(dem_mean_out, 1)

    print("[SAVE] terrain_relative_elevation_500m.tif", flush=True)
    with rasterio.open(rel_path, "w", **profile) as dst:
        dst.write(rel_out, 1)

print(f"[DONE] {mean_path}", flush=True)
print(f"[DONE] {rel_path}", flush=True)