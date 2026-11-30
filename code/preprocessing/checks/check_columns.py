import pandas as pd

fire = pd.read_csv("/Users/sonminseon/Downloads/deeplearning_project/00_raw/WSQ000301.csv", encoding="utf-8-sig")

print(fire["FRFR_OCCRR_CAUS_NM"].value_counts(dropna=False))
print(fire["FRFR_OCCRR_CAUS_NM"].unique())