import zipfile
import tempfile
from pathlib import Path
import geopandas as gpd
import pandas as pd
from lc_schema import YEAR, clean_code, L3_NAME_MAP, landcover_class, landcover_class_code

ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
POLE_PATH = ROOT / "01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"
POLE_LAYER = "pole_meta_5179__pole_metadata"
ZIP_DIR = ROOT / f"00_raw/토지피복_{YEAR}_세분류"
OUT_DIR = ROOT / "01_preprocessed_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MATCHED_OUT = OUT_DIR / f"landcover_point_{YEAR}_matched.csv"
FINAL_OUT = OUT_DIR / f"pole_landcover_point_{YEAR}.csv"

for p in [MATCHED_OUT, FINAL_OUT]:
    if p.exists():
        p.unlink()

print("pole 불러오는 중...")
pole = gpd.read_file(POLE_PATH, layer=POLE_LAYER)
if "pole_id" not in pole.columns:
    raise ValueError("pole 데이터에 pole_id 컬럼이 없음")
pole = pole[["pole_id", "geometry"]].copy()
if pole.crs is None:
    raise ValueError("pole CRS가 없음")
pole = pole.to_crs(epsg=5179)
_ = pole.sindex
print("pole 개수:", len(pole))

zips = sorted(ZIP_DIR.glob("*.zip"))
print("zip 개수:", len(zips))
if len(zips) == 0:
    raise FileNotFoundError(f"zip 파일 없음: {ZIP_DIR}")

written_header = False
matched_pole_ids = set()

for i, zip_path in enumerate(zips, 1):
    print(f"\n[{i}/{len(zips)}] 처리 중: {zip_path.name}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            try:
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmp)
            except Exception as e:
                print("  -> zip 압축해제 실패:", e)
                continue

            shps = list(tmp.rglob("*.shp"))
            tile_results = []

            for shp in shps:
                try:
                    lc = gpd.read_file(shp)
                    if len(lc) == 0 or lc.crs is None or "L3_CODE" not in lc.columns:
                        continue
                    lc = lc[["L3_CODE", "geometry"]].copy()
                    lc = lc.to_crs(epsg=5179)
                    lc["geometry"] = lc.geometry.buffer(0)
                    lc = lc[~lc.geometry.is_empty & lc.geometry.notna()].copy()
                    if len(lc) == 0:
                        continue

                    minx, miny, maxx, maxy = lc.total_bounds
                    candidate_idx = list(pole.sindex.intersection((minx, miny, maxx, maxy)))
                    if len(candidate_idx) == 0:
                        continue

                    pole_sub = pole.iloc[candidate_idx].copy()
                    if matched_pole_ids:
                        pole_sub = pole_sub[~pole_sub["pole_id"].isin(matched_pole_ids)]
                    if len(pole_sub) == 0:
                        continue

                    joined = gpd.sjoin(pole_sub, lc, how="inner", predicate="within")
                    if len(joined) == 0:
                        continue

                    joined["L3_CODE"] = joined["L3_CODE"].apply(clean_code)
                    joined["landcover_name"] = joined["L3_CODE"].map(L3_NAME_MAP)
                    joined["landcover_class"] = joined["L3_CODE"].apply(landcover_class)
                    joined["landcover_class_code"] = joined["L3_CODE"].apply(landcover_class_code).astype("uint8")
                    joined["source_zip"] = zip_path.name

                    keep_cols = [
                        "pole_id", "L3_CODE", "landcover_name",
                        "landcover_class", "landcover_class_code", "source_zip"
                    ]
                    joined_df = joined[keep_cols].drop_duplicates(subset=["pole_id"])
                    tile_results.append(joined_df)

                except Exception as e:
                    print("  -> shp 처리 실패:", shp.name, "/", e)
                    continue

            if not tile_results:
                print("  -> 매칭 없음")
                continue

            tile_df = pd.concat(tile_results, ignore_index=True).drop_duplicates("pole_id")
            if matched_pole_ids:
                tile_df = tile_df[~tile_df["pole_id"].isin(matched_pole_ids)]
            if len(tile_df) == 0:
                print("  -> 신규 매칭 없음")
                continue

            tile_df.to_csv(MATCHED_OUT, mode="a", header=not written_header, index=False, encoding="utf-8-sig")
            written_header = True
            matched_pole_ids.update(tile_df["pole_id"].tolist())
            print(f"  -> 신규 매칭 pole 수: {len(tile_df)}")
            print(f"  -> 누적 매칭 pole 수: {len(matched_pole_ids)}")

    except Exception as e:
        print(f"  -> zip 전체 처리 실패: {zip_path.name}")
        print("     에러:", e)
        continue

print("\n최종 결과 정리 중...")
if not MATCHED_OUT.exists():
    raise FileNotFoundError("매칭 결과 파일이 생성되지 않음")

matched = pd.read_csv(MATCHED_OUT, dtype={"L3_CODE": str})
matched["L3_CODE"] = matched["L3_CODE"].apply(clean_code)
matched = matched.drop_duplicates("pole_id")

pole_id_df = pd.DataFrame({"pole_id": pole["pole_id"].values})
final = pole_id_df.merge(matched, on="pole_id", how="left")
final.to_csv(FINAL_OUT, index=False, encoding="utf-8-sig")

print("완료:", FINAL_OUT)
print("전체 pole 수:", len(final))
print("매칭 pole 수:", final["L3_CODE"].notna().sum())
print("미매칭 pole 수:", final["L3_CODE"].isna().sum())
print(final["landcover_class"].value_counts(dropna=False).head(30))
