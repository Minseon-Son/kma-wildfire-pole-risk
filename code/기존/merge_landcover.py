import geopandas as gpd
import pandas as pd
from pathlib import Path
from tqdm import tqdm

in_dir = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/토지피복_2023_세분류_unzip")
out_path = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/landcover_2023_detail_merged.gpkg"

shps = list(in_dir.rglob("*.shp"))
print("shp 개수:", len(shps))

gdfs = []

for shp in tqdm(shps):
    try:
        gdf = gpd.read_file(shp)

        if len(gdf) == 0:
            continue

        gdf["source_file"] = shp.name

        # CRS 없으면 일단 확인
        if gdf.crs is None:
            print("CRS 없음:", shp)
            continue

        # 전신주/terrain이 EPSG:5179 기준이면 통일
        gdf = gdf.to_crs(epsg=5179)

        gdfs.append(gdf)

    except Exception as e:
        print("읽기 실패:", shp, e)

merged = pd.concat(gdfs, ignore_index=True)
merged = gpd.GeoDataFrame(merged, geometry="geometry", crs="EPSG:5179")

print("병합 row 수:", len(merged))
print("컬럼:", merged.columns.tolist())
print(merged.head())

merged.to_file(out_path, layer="landcover_2025", driver="GPKG")

print("저장 완료:", out_path)