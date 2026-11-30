from pathlib import Path
import geopandas as gpd
import pandas as pd
from tqdm import tqdm
from lc_schema import YEAR, clean_code, L3_NAME_MAP, landcover_class, landcover_class_code

ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
IN_DIR = ROOT / f"00_raw/토지피복_{YEAR}_세분류_unzip"
OUT_PATH = ROOT / f"01_preprocessed_data/landcover_{YEAR}_detail_merged.gpkg"
OUT_LAYER = f"landcover_{YEAR}"

shps = sorted(IN_DIR.rglob("*.shp"))
print("shp 개수:", len(shps))

gdfs = []
for shp in tqdm(shps):
    try:
        gdf = gpd.read_file(shp)
        if len(gdf) == 0:
            continue
        if gdf.crs is None:
            print("CRS 없음:", shp)
            continue
        if "L3_CODE" not in gdf.columns:
            print("L3_CODE 없음:", shp, gdf.columns.tolist())
            continue

        gdf = gdf[["L3_CODE", "geometry"]].copy()
        gdf = gdf.to_crs(epsg=5179)
        gdf["L3_CODE"] = gdf["L3_CODE"].apply(clean_code)
        gdf["landcover_name"] = gdf["L3_CODE"].map(L3_NAME_MAP)
        gdf["landcover_class"] = gdf["L3_CODE"].apply(landcover_class)
        gdf["landcover_class_code"] = gdf["L3_CODE"].apply(landcover_class_code).astype("uint8")
        gdf["source_file"] = shp.name
        gdfs.append(gdf)
    except Exception as e:
        print("읽기 실패:", shp, e)

if len(gdfs) == 0:
    raise RuntimeError("병합할 shp가 없음")

merged = pd.concat(gdfs, ignore_index=True)
merged = gpd.GeoDataFrame(merged, geometry="geometry", crs="EPSG:5179")
merged["geometry"] = merged.geometry.buffer(0)
merged = merged[~merged.geometry.is_empty & merged.geometry.notna()].copy()

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
merged.to_file(OUT_PATH, layer=OUT_LAYER, driver="GPKG")

print("저장 완료:", OUT_PATH)
print("layer:", OUT_LAYER)
print("row 수:", len(merged))
print(merged["landcover_class"].value_counts(dropna=False).head(30))
