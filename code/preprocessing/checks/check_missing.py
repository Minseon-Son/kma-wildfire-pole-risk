import pandas as pd

path = "/Users/sonminseon/Downloads/deeplearning_project/03_output/pole_terrain_features_v2.csv"

df = pd.read_csv(path)

print("shape:", df.shape)
print("unique pole_id:", df["pole_id"].nunique())
print("duplicated pole_id:", df["pole_id"].duplicated().sum())

print("\n[전체 결측 개수]")
print(df.isna().sum())

print("\n[결측 있는 컬럼만]")
na_cols = df.isna().sum()
print(na_cols[na_cols > 0])

print("\n[지형 feature 결측 확인]")
terrain_cols = [
    "elevation_1",
    "slope_1",
    "aspect_1",
    "roughness_1",
    "tpi_1",
    "tri_1",
    "rel_elev_500m_1"
]

print(df[terrain_cols].isna().sum())

print("\n[지형 feature 중 결측 있는 행 수]")
print(df[terrain_cols].isna().any(axis=1).sum())