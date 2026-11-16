import zipfile
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd


# =========================================================
# 0. 경로 설정
# =========================================================

POLE_PATH = "/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_meta/pole_meta_v2.gpkg"
POLE_LAYER = "pole_meta_5179__pole_metadata"

ZIP_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/토지피복_2023_세분류")

OUT_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MATCHED_OUT = OUT_DIR / "landcover_point_2023_matched.csv"
FINAL_OUT = OUT_DIR / "pole_landcover_point_2023.csv"


# =========================================================
# 1. L3_CODE 매핑
# =========================================================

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


def landcover_group(code):
    code = str(code).zfill(3)

    if code in ["311", "321", "331"]:
        return "forest"

    if code in ["411", "423"]:
        return "grass"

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

    if code in ["421", "422"]:
        return "managed_grass"

    return "other"


def clean_l3_code(series):
    """
    L3_CODE가 311, 311.0, '311 ' 이런 식으로 들어와도 3자리 문자열로 정리.
    """
    return (
        series.astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(3)
    )


# =========================================================
# 2. 기존 결과 삭제 여부
# =========================================================

# 새로 돌릴 때 기존 파일 있으면 삭제
if MATCHED_OUT.exists():
    MATCHED_OUT.unlink()

if FINAL_OUT.exists():
    FINAL_OUT.unlink()


# =========================================================
# 3. pole 불러오기
# =========================================================

print("pole 불러오는 중...")

pole = gpd.read_file(POLE_PATH, layer=POLE_LAYER)

if "pole_id" not in pole.columns:
    raise ValueError("pole 데이터에 pole_id 컬럼이 없음")

pole = pole[["pole_id", "geometry"]].copy()

if pole.crs is None:
    raise ValueError("pole CRS가 없음")

pole = pole.to_crs(epsg=5179)

print("pole 개수:", len(pole))
print("pole CRS:", pole.crs)

# spatial index 미리 생성
print("pole spatial index 생성 중...")
_ = pole.sindex
print("spatial index 완료")


# =========================================================
# 4. zip 하나씩 처리
# =========================================================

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

            # zip 압축 해제
            try:
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmp)
            except Exception as e:
                print("  -> zip 압축해제 실패:", e)
                continue

            # shp 찾기
            shps = list(tmp.rglob("*.shp"))

            if len(shps) == 0:
                print("  -> shp 없음")
                continue

            tile_results = []

            for shp in shps:
                try:
                    lc = gpd.read_file(shp)

                    if len(lc) == 0:
                        continue

                    if lc.crs is None:
                        print("  -> CRS 없음, 건너뜀:", shp.name)
                        continue

                    if "L3_CODE" not in lc.columns:
                        print("  -> L3_CODE 없음, 컬럼 확인 필요:", shp.name)
                        print("     columns:", lc.columns.tolist())
                        continue

                    # 필요한 컬럼만 남김
                    lc = lc[["L3_CODE", "geometry"]].copy()

                    # 좌표계 통일
                    lc = lc.to_crs(epsg=5179)

                    # 토지피복 타일 bbox
                    minx, miny, maxx, maxy = lc.total_bounds

                    # bbox와 겹치는 pole 후보만 추출
                    candidate_idx = list(pole.sindex.intersection((minx, miny, maxx, maxy)))

                    if len(candidate_idx) == 0:
                        continue

                    pole_sub = pole.iloc[candidate_idx].copy()

                    # 이미 매칭된 pole은 제외
                    # 타일 경계 중복 방지
                    if len(matched_pole_ids) > 0:
                        pole_sub = pole_sub[~pole_sub["pole_id"].isin(matched_pole_ids)]

                    if len(pole_sub) == 0:
                        continue

                    # 공간조인: pole point가 토지피복 polygon 내부에 있는지
                    joined = gpd.sjoin(
                        pole_sub,
                        lc,
                        how="inner",
                        predicate="within"
                    )

                    if len(joined) == 0:
                        continue

                    joined["L3_CODE"] = clean_l3_code(joined["L3_CODE"])
                    joined["landcover_name"] = joined["L3_CODE"].map(L3_NAME_MAP)
                    joined["landcover_group"] = joined["L3_CODE"].apply(landcover_group)
                    joined["source_zip"] = zip_path.name

                    keep_cols = [
                        "pole_id",
                        "L3_CODE",
                        "landcover_name",
                        "landcover_group",
                        "source_zip",
                    ]

                    joined_df = joined[keep_cols].copy()

                    # 혹시 한 pole이 여러 polygon에 걸리면 첫 번째만
                    joined_df = joined_df.drop_duplicates(subset=["pole_id"])

                    tile_results.append(joined_df)

                except Exception as e:
                    print("  -> shp 처리 실패:", shp.name, "/", e)
                    continue

            if len(tile_results) == 0:
                print("  -> 매칭 없음")
                continue

            tile_df = pd.concat(tile_results, ignore_index=True)
            tile_df = tile_df.drop_duplicates(subset=["pole_id"])

            # 이미 저장된 pole 다시 제거
            if len(matched_pole_ids) > 0:
                tile_df = tile_df[~tile_df["pole_id"].isin(matched_pole_ids)]

            if len(tile_df) == 0:
                print("  -> 신규 매칭 없음")
                continue

            # 중간 저장
            tile_df.to_csv(
                MATCHED_OUT,
                mode="a",
                header=not written_header,
                index=False,
                encoding="utf-8-sig"
            )

            written_header = True

            # 매칭된 pole 기록
            matched_pole_ids.update(tile_df["pole_id"].tolist())

            print(f"  -> 신규 매칭 pole 수: {len(tile_df)}")
            print(f"  -> 누적 매칭 pole 수: {len(matched_pole_ids)}")

    except Exception as e:
        print(f"  -> zip 전체 처리 실패: {zip_path.name}")
        print("     에러:", e)
        continue


# =========================================================
# 5. 최종 full pole_id 기준으로 붙이기
# =========================================================

print("\n최종 결과 정리 중...")

if not MATCHED_OUT.exists():
    raise FileNotFoundError("매칭 결과 파일이 생성되지 않음. 경로/좌표계/L3_CODE 확인 필요.")

matched = pd.read_csv(MATCHED_OUT, dtype={"L3_CODE": str})
matched["L3_CODE"] = matched["L3_CODE"].astype(str).str.zfill(3)

# 혹시 중복 있으면 제거
matched = matched.drop_duplicates(subset=["pole_id"])

pole_id_df = pd.DataFrame({"pole_id": pole["pole_id"].values})

final = pole_id_df.merge(matched, on="pole_id", how="left")

final.to_csv(FINAL_OUT, index=False, encoding="utf-8-sig")

print("\n완료!")
print("matched 저장:", MATCHED_OUT)
print("final 저장:", FINAL_OUT)
print("전체 pole 수:", len(final))
print("매칭 pole 수:", final["L3_CODE"].notna().sum())
print("미매칭 pole 수:", final["L3_CODE"].isna().sum())
print("매칭률:", round(final["L3_CODE"].notna().mean() * 100, 2), "%")

print("\n토지피복 그룹 분포:")
print(final["landcover_group"].value_counts(dropna=False))