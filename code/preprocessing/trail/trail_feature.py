from pathlib import Path
import zipfile
import tempfile
import geopandas as gpd
import pandas as pd
import numpy as np

# =========================================================
# 경로 설정
# =========================================================
POLE_PATH = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/pole_meta/pole_meta_v2.gpkg")
TRAIL_ZIP = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/등산로.zip")

OUT_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data/trail_features")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / "pole_trail_features_all.csv"

TARGET_CRS = "EPSG:5179"

# 너무 오래 걸리면 일단 [100, 500, 1000]만 먼저 돌려도 됨
BUFFER_LIST = [100, 500, 1000, 3000, 5000]


# =========================================================
# 유틸
# =========================================================
def normalize_yn(series):
    """
    Y/N, 예/아니오, 1/0 섞여 있을 때 최대한 0/1로 변환
    """
    s = series.astype(str).str.strip().str.upper()
    return np.where(s.isin(["Y", "YES", "1", "TRUE", "T", "예", "있음"]), 1, 0)


def clean_colname(c):
    """
    shp 컬럼명이 이상할 때 대비해서 안전하게 컬럼명 정리
    """
    return str(c).strip().replace(" ", "_")


# =========================================================
# 1. 등산로 zip 해제 후 읽기
# =========================================================
tmp_dir = tempfile.mkdtemp()

with zipfile.ZipFile(TRAIL_ZIP, "r") as z:
    z.extractall(tmp_dir)

shp_files = list(Path(tmp_dir).rglob("*.shp"))

if len(shp_files) == 0:
    raise FileNotFoundError("zip 안에서 shp 파일을 찾지 못했습니다.")

trail_path = shp_files[0]
print("등산로 shp:", trail_path)

trail = gpd.read_file(trail_path)
trail.columns = [clean_colname(c) for c in trail.columns]

print("trail rows:", len(trail))
print("trail crs:", trail.crs)
print("trail columns:")
print(trail.columns.tolist())

if trail.crs is None:
    raise ValueError("등산로 CRS가 없습니다. .prj 파일 확인 필요")

trail = trail.to_crs(TARGET_CRS)
trail = trail[trail.geometry.notna()].copy()
trail = trail[~trail.geometry.is_empty].copy()

trail = trail.reset_index(drop=True)
trail["trail_idx"] = trail.index

# geometry 기반 실제 길이
trail["trail_geom_len_m"] = trail.geometry.length
trail["trail_geom_len_km"] = trail["trail_geom_len_m"] / 1000


# =========================================================
# 2. 등산로 속성 컬럼 자동 정리
# =========================================================
# shp라서 긴 컬럼명이 10자 근처로 잘려 있을 수 있음
# 실제 있는 컬럼만 자동으로 사용함

possible_cols = [
    "PMNTN_SN",
    "MNTN_CODE",
    "MNTN_NM",
    "PMNTN_NM",
    "PMNTN_MAIN",
    "PMNTN_LT",
    "PMNTN_DFFL",
    "PMNTN_UPPL",
    "PMNTN_GODN",
    "PMNTN_MTRQ",
    "PMNTN_CNRL",
    "PMNTN_CLS_",
    "PMNTN_RISK",
    "PMNTN_RECO",
    "DATA_STDR_",
    "MNTN_ID",
]

attr_cols = [c for c in possible_cols if c in trail.columns]

# 혹시 컬럼명이 살짝 다르면 전체 컬럼 확인해서 여기에 추가하면 됨
print("사용할 등산로 속성 컬럼:", attr_cols)

# 숫자형으로 바꿀 수 있는 애들
for c in ["PMNTN_LT", "PMNTN_UPPL", "PMNTN_GODN"]:
    if c in trail.columns:
        trail[c] = pd.to_numeric(trail[c], errors="coerce")

# Y/N형 파생
yn_cols = {
    "PMNTN_CNRL": "trail_control_yn",
    "PMNTN_CLS_": "trail_closed_yn",
    "PMNTN_RISK": "trail_risk_yn",
    "PMNTN_RECO": "trail_recommend_yn",
}

for raw_col, new_col in yn_cols.items():
    if raw_col in trail.columns:
        trail[new_col] = normalize_yn(trail[raw_col])


# =========================================================
# 3. pole 읽기
# =========================================================
pole = gpd.read_file(POLE_PATH)

print("pole rows:", len(pole))
print("pole crs:", pole.crs)

if pole.crs is None:
    pole = pole.set_crs("EPSG:4326")

pole = pole.to_crs(TARGET_CRS)
pole = pole[pole.geometry.notna()].copy()
pole = pole[~pole.geometry.is_empty].copy()

if "pole_id" not in pole.columns:
    pole["pole_id"] = np.arange(len(pole))

pole = pole[["pole_id", "geometry"]].copy()


# =========================================================
# 4. 가장 가까운 등산로: 속성 전부 붙이기
# =========================================================
print("nearest trail 계산 중...")

nearest_join_cols = ["trail_idx", "trail_geom_len_m", "trail_geom_len_km"] + attr_cols
nearest_join_cols = list(dict.fromkeys(nearest_join_cols))  # 중복 제거

nearest = gpd.sjoin_nearest(
    pole,
    trail[nearest_join_cols + ["geometry"]],
    how="left",
    distance_col="nearest_trail_dist_m"
)

nearest = nearest.sort_values(["pole_id", "nearest_trail_dist_m"])
nearest = nearest.drop_duplicates("pole_id", keep="first")

# nearest_ prefix 붙이기
rename_dict = {}
for c in nearest_join_cols:
    rename_dict[c] = f"nearest_{c}"

nearest = nearest.rename(columns=rename_dict)

nearest_cols = ["pole_id", "nearest_trail_dist_m"] + [f"nearest_{c}" for c in nearest_join_cols]
nearest_cols = [c for c in nearest_cols if c in nearest.columns]

features = nearest[nearest_cols].copy()

print("nearest feature shape:", features.shape)


# =========================================================
# 5. 반경별 등산로 요약 피처 전부 붙이기
# =========================================================
print("buffer feature 계산 중...")

# 요약에 쓸 컬럼
summary_cols = ["trail_idx", "trail_geom_len_m", "trail_geom_len_km"]

for c in ["PMNTN_LT", "PMNTN_UPPL", "PMNTN_GODN"]:
    if c in trail.columns:
        summary_cols.append(c)

for c in yn_cols.values():
    if c in trail.columns:
        summary_cols.append(c)

summary_cols = list(dict.fromkeys(summary_cols))

trail_for_join = trail[summary_cols + ["geometry"]].copy()

for r in BUFFER_LIST:
    print(f"\n===== {r}m buffer =====")

    buf = pole[["pole_id", "geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(r)

    joined = gpd.sjoin(
        trail_for_join,
        buf,
        how="inner",
        predicate="intersects"
    )

    if len(joined) == 0:
        empty = pd.DataFrame({"pole_id": pole["pole_id"]})
        empty[f"has_trail_{r}m"] = 0
        empty[f"trail_count_{r}m"] = 0
        empty[f"trail_total_intersect_len_m_{r}m"] = 0.0
        empty[f"trail_density_{r}m"] = 0.0

        features = features.merge(empty, on="pole_id", how="left")
        continue

    # buffer geometry 붙이기
    joined = joined.merge(
        buf[["pole_id", "geometry"]].rename(columns={"geometry": "buffer_geom"}),
        on="pole_id",
        how="left"
    )

    # 실제 buffer 안에 들어간 등산로 길이 계산
    # 대용량이라 느릴 수 있음
    joined["intersect_len_m"] = joined.apply(
        lambda row: row.geometry.intersection(row.buffer_geom).length,
        axis=1
    )

    # 기본 길이/개수 요약
    agg_dict = {
        "trail_idx": "nunique",
        "intersect_len_m": "sum",
        "trail_geom_len_m": ["sum", "mean", "max"],
        "trail_geom_len_km": ["sum", "mean", "max"],
    }

    # 속성 숫자 요약
    if "PMNTN_LT" in joined.columns:
        agg_dict["PMNTN_LT"] = ["sum", "mean", "max"]

    if "PMNTN_UPPL" in joined.columns:
        agg_dict["PMNTN_UPPL"] = ["mean", "max"]

    if "PMNTN_GODN" in joined.columns:
        agg_dict["PMNTN_GODN"] = ["mean", "max"]

    # Y/N count
    for c in yn_cols.values():
        if c in joined.columns:
            agg_dict[c] = "sum"

    agg = joined.groupby("pole_id").agg(agg_dict)

    # multiindex column flatten
    agg.columns = [
        "_".join([str(x) for x in col if str(x) != ""])
        for col in agg.columns
    ]
    agg = agg.reset_index()

    # 컬럼명 정리
    rename = {
        "trail_idx_nunique": f"trail_count_{r}m",
        "intersect_len_m_sum": f"trail_total_intersect_len_m_{r}m",
        "trail_geom_len_m_sum": f"trail_geom_len_m_sum_{r}m",
        "trail_geom_len_m_mean": f"trail_geom_len_m_mean_{r}m",
        "trail_geom_len_m_max": f"trail_geom_len_m_max_{r}m",
        "trail_geom_len_km_sum": f"trail_geom_len_km_sum_{r}m",
        "trail_geom_len_km_mean": f"trail_geom_len_km_mean_{r}m",
        "trail_geom_len_km_max": f"trail_geom_len_km_max_{r}m",
    }

    if "PMNTN_LT_sum" in agg.columns:
        rename["PMNTN_LT_sum"] = f"trail_attr_len_km_sum_{r}m"
    if "PMNTN_LT_mean" in agg.columns:
        rename["PMNTN_LT_mean"] = f"trail_attr_len_km_mean_{r}m"
    if "PMNTN_LT_max" in agg.columns:
        rename["PMNTN_LT_max"] = f"trail_attr_len_km_max_{r}m"

    if "PMNTN_UPPL_mean" in agg.columns:
        rename["PMNTN_UPPL_mean"] = f"trail_up_time_mean_{r}m"
    if "PMNTN_UPPL_max" in agg.columns:
        rename["PMNTN_UPPL_max"] = f"trail_up_time_max_{r}m"

    if "PMNTN_GODN_mean" in agg.columns:
        rename["PMNTN_GODN_mean"] = f"trail_down_time_mean_{r}m"
    if "PMNTN_GODN_max" in agg.columns:
        rename["PMNTN_GODN_max"] = f"trail_down_time_max_{r}m"

    for raw_col, new_col in yn_cols.items():
        if f"{new_col}_sum" in agg.columns:
            rename[f"{new_col}_sum"] = f"{new_col}_count_{r}m"

    agg = agg.rename(columns=rename)

    # 존재여부 / 밀도
    agg[f"has_trail_{r}m"] = 1
    buffer_area = np.pi * (r ** 2)
    agg[f"trail_density_{r}m"] = agg[f"trail_total_intersect_len_m_{r}m"] / buffer_area

    features = features.merge(agg, on="pole_id", how="left")

    # 결측 0 채우기
    new_cols = [c for c in agg.columns if c != "pole_id"]
    for c in new_cols:
        if c.startswith("trail_") or c.startswith("has_"):
            features[c] = features[c].fillna(0)

    print("현재 feature shape:", features.shape)


# =========================================================
# 6. 난이도 nearest는 모델용 코드도 추가
# =========================================================
# 난이도 값이 실제로 어떻게 들어있는지 모르니까 factorize로 임시 코드화
difficulty_col = "nearest_PMNTN_DFFL"
if difficulty_col in features.columns:
    features["nearest_trail_difficulty_code"] = pd.factorize(
        features[difficulty_col].astype(str)
    )[0]
    features.loc[features[difficulty_col].isna(), "nearest_trail_difficulty_code"] = -1


# =========================================================
# 7. 저장
# =========================================================
features.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

print("\n완료:", OUT_PATH)
print("최종 shape:", features.shape)
print(features.head())