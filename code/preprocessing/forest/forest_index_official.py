import pandas as pd
import numpy as np

INPUT_PATH = "/Users/sonminseon/Downloads/deeplearning_project/03_output/임상지수/pole_forest_joined_2020_2024.csv"
OUTPUT_PATH = "/Users/sonminseon/Downloads/deeplearning_project/03_output/임상지수/pole_forest_index_2020_2024.csv"
## 기상청 빅데이터 콘테스트 용으로는 Official 임상지수만 사용하였음.

def to_int_safe(x):
    if pd.isna(x):
        return np.nan
    try:
        return int(float(x))
    except:
        return np.nan


def get_forest_type_name(frtp_cd):
    """
    FRTP_CD
    1 = 침엽수림
    2 = 활엽수림
    3 = 혼효림
    4 = 죽림
    0 = 무립목지/비산림
    """
    v = to_int_safe(frtp_cd)

    mapping = {
        1: "coniferous",
        2: "broadleaf",
        3: "mixed",
        4: "bamboo",
        0: "non_forest",
    }

    return mapping.get(v, "unknown")


def official_forest_index(frtp_cd):
    """
    공식 임상지수 FMI
    침엽수림 = 2
    혼효림 = 3
    활엽수림 = 10

    죽림/비산림은 공식 산식에 명시 없음 -> 0 처리
    """
    forest_type = get_forest_type_name(frtp_cd)

    mapping = {
        "coniferous": 2.0,
        "mixed": 3.0,
        "broadleaf": 10.0,
        "bamboo": 0.0,
        "non_forest": 0.0,
        "unknown": np.nan,
    }

    return mapping.get(forest_type, np.nan)


def stocked_factor(storunst):
    """
    STORUNST
    1 = 입목지
    2 = 무립목지
    0 = 비산림
    """
    v = to_int_safe(storunst)

    mapping = {
        1: 1.00,
        2: 0.35,
        0: 0.00,
    }

    return mapping.get(v, 1.00)


def density_factor(dnst_cd):
    """
    DNST_CD
    A = 소
    B = 중
    C = 밀
    """
    if pd.isna(dnst_cd):
        return 1.00

    s = str(dnst_cd).strip().upper()

    mapping = {
        "A": 0.85,
        "B": 1.00,
        "C": 1.15,
    }

    return mapping.get(s, 1.00)


def species_factor(koftr_grou):
    """
    KOFTR_GROU 수종그룹 보정.
    pole별 차이를 더 주기 위한 비공식 보정.
    """
    v = to_int_safe(koftr_grou)

    if pd.isna(v):
        return 1.00

    # 침엽수류
    if v in [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]:
        if v in [11, 12, 13, 14, 15]:
            return 1.10
        else:
            return 1.05

    # 낙엽활엽수류
    if 30 <= v <= 49:
        if v in [31, 32, 33, 34]:
            return 1.08
        else:
            return 1.03

    # 상록활엽수류
    if 60 <= v <= 68:
        return 1.02

    # 혼효림
    if v == 77:
        return 1.07

    # 죽림
    if v == 78:
        return 0.80

    # 미립목지/제지/관목/주거지/초지/경작지/수체/과수원/비산림
    if v in [81, 82, 83, 91, 92, 93, 94, 95, 99]:
        return 0.00

    return 1.00


def custom_forest_index(row):
    """
    비공식 커스텀 임상지수.
    
    공식 FMI를 base로 두고,
    pole별 차이가 더 나도록 아래를 추가 반영:
    - STORUNST: 입목지/무립목지/비산림
    - DNST_CD: 밀도
    - KOFTR_GROU: 수종그룹
    
    최종 범위: 0~10
    """
    base = official_forest_index(row["FRTP_CD"])

    if pd.isna(base):
        return np.nan

    if base == 0:
        return 0.0

    f_stocked = stocked_factor(row["STORUNST"])
    f_density = density_factor(row["DNST_CD"])
    f_species = species_factor(row["KOFTR_GROU"])

    value = base * f_stocked * f_density * f_species
    value = np.clip(value, 0, 10)

    return round(float(value), 4)


df = pd.read_csv(INPUT_PATH)

required_cols = [
    "pole_id",
    "STORUNST",
    "FRTP_CD",
    "KOFTR_GROU",
    "DNST_CD",
]

missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"필수 컬럼 없음: {missing}")

# 공식 임상지수
df["forest_index_official"] = df["FRTP_CD"].apply(official_forest_index)

# 비공식 커스텀 임상지수
df["forest_index_custom"] = df.apply(custom_forest_index, axis=1)

# 확인용 컬럼
df["forest_type_name"] = df["FRTP_CD"].apply(get_forest_type_name)

# pole_id 중복 확인
dup_count = df["pole_id"].duplicated().sum()
print(f"rows: {len(df):,}")
print(f"duplicated pole_id: {dup_count:,}")

# 분포 확인
print(
    df[["forest_type_name", "forest_index_official", "forest_index_custom"]]
    .groupby("forest_type_name")
    .agg(
        count=("forest_type_name", "size"),
        official_mean=("forest_index_official", "mean"),
        official_min=("forest_index_official", "min"),
        official_max=("forest_index_official", "max"),
        custom_mean=("forest_index_custom", "mean"),
        custom_min=("forest_index_custom", "min"),
        custom_max=("forest_index_custom", "max"),
    )
)

# 저장
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print(f"saved: {OUTPUT_PATH}")