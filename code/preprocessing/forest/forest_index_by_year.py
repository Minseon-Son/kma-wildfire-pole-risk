import pandas as pd
import numpy as np
from pathlib import Path

base_dir = Path("/Users/sonminseon/Downloads/deeplearning_project")

# 임상도 버전별 join 결과
# 2014~2019는 같은 임상도라서 하나만 읽고 연도별로 복제 저장
input_files = {
    (2020, 2024): base_dir / "03_output" / "임상지수" / "pole_forest_joined_2020_2024.csv",

    # 나중에 있으면 주석 해제
    # (2020, 2020): base_dir / "03_output" / "pole_forest_joined_2020.csv",
    # (2021, 2021): base_dir / "03_output" / "pole_forest_joined_2021.csv",
    # (2022, 2022): base_dir / "03_output" / "pole_forest_joined_2022.csv",
    # (2023, 2023): base_dir / "03_output" / "pole_forest_joined_2023.csv",
}

output_dir = base_dir / "03_output" / "forest_index_by_year"
output_dir.mkdir(parents=True, exist_ok=True)


def clean_code(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    if value in ["", "nan", "None", "<NA>"]:
        return np.nan

    # shp/dbf에서 1.0처럼 들어온 경우 처리
    if value.endswith(".0"):
        value = value[:-2]

    return value


def species_score(code):
    code = clean_code(code)

    if pd.isna(code):
        return 0.0

    # 소나무
    if code == "11":
        return 10.0

    # 잣나무, 리기다소나무, 곰솔
    if code in ["12", "14", "15"]:
        return 9.0

    # 기타 침엽수
    if code in ["10", "13", "16", "17", "18", "19", "20", "21"]:
        return 8.0

    # 침활혼효림
    if code == "77":
        return 5.0

    # 죽림
    if code == "78":
        return 3.0

    try:
        c = int(code)
    except ValueError:
        return 0.0

    # 활엽수
    if c == 30 or 31 <= c <= 49:
        return 3.0

    # 상록활엽수
    if 60 <= c <= 68:
        return 4.0

    # 비산림/기타
    if 81 <= c <= 99:
        return 0.0

    return 0.0


def make_forest_index(df):
    required_cols = ["pole_id", "STORUNST", "FRTP_CD", "KOFTR_GROU", "DNST_CD"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"필수 컬럼 없음: {missing}")

    for col in ["STORUNST", "FRTP_CD", "KOFTR_GROU", "DNST_CD"]:
        df[col] = df[col].apply(clean_code)

    # 1. 산림/비산림 weight
    presence_weight_map = {
        "1": 1.0,  # 입목지
        "2": 0.4,  # 무립목지
        "0": 0.0,  # 비산림
    }

    df["forest_presence_weight"] = df["STORUNST"].map(presence_weight_map).fillna(0.0).astype(float)

    # FRTP_CD가 산림 유형이면 보정
    # spatial join 결과 STORUNST가 비어도 임상코드가 산림이면 산림으로 처리
    forest_type_mask = df["FRTP_CD"].isin(["1", "2", "3", "4"])
    df.loc[forest_type_mask & df["forest_presence_weight"].eq(0), "forest_presence_weight"] = 1.0

    # 2. 공식 FMI 점수
    fmi_score_map = {
        "1": 10.0,  # 침엽수림
        "2": 2.0,   # 활엽수림
        "3": 3.0,   # 혼효림
        "4": 3.0,   # 죽림
        "0": 0.0,
    }

    df["fmi_score"] = df["FRTP_CD"].map(fmi_score_map).fillna(0.0).astype(float)

    # 3. 수종그룹 점수
    df["species_score"] = df["KOFTR_GROU"].apply(species_score).astype(float)

    # 4. 밀도 점수
    # 발생도 기준: 소밀도 A를 높게
    density_score_map = {
        "A": 10.0,
        "B": 6.67,
        "C": 3.33,
    }

    df["density_score"] = df["DNST_CD"].map(density_score_map).fillna(0.0).astype(float)

    # 비산림은 모든 점수 0
    nonforest_mask = df["forest_presence_weight"].eq(0)

    df.loc[nonforest_mask, "fmi_score"] = 0.0
    df.loc[nonforest_mask, "species_score"] = 0.0
    df.loc[nonforest_mask, "density_score"] = 0.0

    # 5. 최종 임상지수: 숫자 하나
    df["forest_index"] = df["forest_presence_weight"] * (
        0.45 * df["fmi_score"]
        + 0.35 * df["species_score"]
        + 0.20 * df["density_score"]
    ) * 10.0

    df["forest_index"] = df["forest_index"].clip(lower=0, upper=100).round(4)

    return df


for (start_year, end_year), input_path in input_files.items():
    print(f"\nprocessing {start_year}-{end_year}")
    print("input:", input_path)

    df = pd.read_csv(input_path, dtype=str)
    df = make_forest_index(df)

    for year in range(start_year, end_year + 1):
        out = df.copy()
        out["year"] = year

        # 최종 저장 컬럼
        keep_cols = [
            "pole_id",
            "year",
            "forest_index",
            "STORUNST",
            "FRTP_CD",
            "KOFTR_GROU",
            "DNST_CD",
            "forest_presence_weight",
            "fmi_score",
            "species_score",
            "density_score",
        ]

        # 없는 컬럼 방어
        keep_cols = [c for c in keep_cols if c in out.columns]
        out = out[keep_cols]

        output_path = output_dir / f"pole_forest_index_{year}.csv"
        out.to_csv(output_path, index=False, encoding="utf-8-sig")

        print("saved:", output_path)
        print(out[["pole_id", "year", "forest_index"]].head())

print("\nfinished.")