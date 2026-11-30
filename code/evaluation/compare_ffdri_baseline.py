# ============================================================
# 실제 화재 발생 이력 기준 성능 비교 - 11~5월 평가 버전
# - y_true: pole 주변 반경 R 안에 실제 화재 발생 여부
# - baseline 1: 산불위험지수 ffdri >= 50  위험 기준
# - baseline 2: 산불위험지수 ffdri >= 85  고위험 기준
# - our model: decision == 1
# - 평가기간: 지정 연도 범위 중 11월~5월만 사용
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from pyproj import Transformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# =========================
# 1. 경로만 수정
# =========================
FFDRI_PATH = r"/Users/sonminseon/Downloads/deeplearning_project/04.modeling/pole_ffdri.parquet"
MODEL_PATH = r"/Users/sonminseon/Downloads/기상청빅콘테스트/260174.csv"

FIRE_PATHS = [
    r"/Users/sonminseon/Downloads/기상청빅콘테스트/Cleaned_data/fire_clean.csv",
    r"/Users/sonminseon/Downloads/기상청빅콘테스트/Cleaned_data/wildfire_cleaned.csv",
]

OUT_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/eval_result_season_11_5")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# 2. 평가 설정
# =========================
EVAL_START = "2015-01-01"
EVAL_END   = "2022-12-31"

# 산불조심기간: 11월~5월
SEASON_MONTHS = [11, 12, 1, 2, 3, 4, 5]

# 메인 1km
RADIUS_LIST_M = [1000]
# 시간 되면 아래로
# RADIUS_LIST_M = [500, 1000, 3000]

# =========================
# 3. 유틸 함수
# =========================
def read_csv_smart(path):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)

def normalize_cols(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"컬럼을 찾을 수 없음. 후보={candidates}, 실제컬럼={list(df.columns)}")

def evaluate_metrics(name, y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "model": name,
        "n": len(y_true),
        "actual_1": int(y_true.sum()),
        "pred_1": int(y_pred.sum()),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# =========================
# 4. 모델 결과 로드
# =========================
print("▶ 모델 결과 로드")

pole = normalize_cols(read_csv_smart(MODEL_PATH))

pole_id_col = find_col(pole, ["pole_id"])
lon_col = find_col(pole, ["lon", "LON", "longitude"])
lat_col = find_col(pole, ["lat", "LAT", "latitude"])
decision_col = find_col(pole, ["decision"])

keep_cols = [pole_id_col, lon_col, lat_col, decision_col]

priority_col = None
for c in pole.columns:
    if c.lower() == "priority_inspection":
        priority_col = c
        keep_cols.append(c)
        break

pole = pole[keep_cols].copy()

rename_dict = {
    pole_id_col: "pole_id",
    lon_col: "lon",
    lat_col: "lat",
    decision_col: "decision",
}
if priority_col is not None:
    rename_dict[priority_col] = "priority_inspection"

pole = pole.rename(columns=rename_dict)

pole["pole_id"] = pole["pole_id"].astype(str)
pole["lon"] = pd.to_numeric(pole["lon"], errors="coerce")
pole["lat"] = pd.to_numeric(pole["lat"], errors="coerce")
pole["decision"] = pd.to_numeric(pole["decision"], errors="coerce").fillna(0).astype(int)

if "priority_inspection" in pole.columns:
    pole["priority_inspection"] = pd.to_numeric(
        pole["priority_inspection"], errors="coerce"
    ).fillna(0).astype(int)

pole = pole.dropna(subset=["lon", "lat"]).copy()
pole = pole[(pole["lon"].between(124, 132)) & (pole["lat"].between(33, 39))].copy()

print("pole rows:", len(pole))
print("decision=1:", int((pole["decision"] == 1).sum()))
if "priority_inspection" in pole.columns:
    print("priority_inspection=1:", int((pole["priority_inspection"] == 1).sum()))

# =========================
# 5. 실제 화재 발생 이력 로드
# =========================
print("\n▶ 실제 화재 발생 이력 로드")

fire_list = []

for fp in FIRE_PATHS:
    fp = Path(fp)
    if not fp.exists():
        print(f"  - 파일 없음 skip: {fp}")
        continue

    tmp = normalize_cols(read_csv_smart(fp))

    date_col = find_col(tmp, ["FIRE_DATE", "fire_date", "date"])
    flon_col = find_col(tmp, ["LON", "lon", "longitude"])
    flat_col = find_col(tmp, ["LAT", "lat", "latitude"])

    tmp = tmp[[date_col, flon_col, flat_col]].copy()
    tmp.columns = ["fire_date", "lon", "lat"]
    tmp["source"] = fp.stem

    fire_list.append(tmp)

if len(fire_list) == 0:
    raise ValueError("화재 파일을 하나도 못 읽음. FIRE_PATHS 확인 필요.")

fires = pd.concat(fire_list, ignore_index=True)

fires["fire_date"] = pd.to_datetime(fires["fire_date"], errors="coerce")
fires["lon"] = pd.to_numeric(fires["lon"], errors="coerce")
fires["lat"] = pd.to_numeric(fires["lat"], errors="coerce")

fires = fires.dropna(subset=["fire_date", "lon", "lat"]).copy()
fires = fires[(fires["lon"].between(124, 132)) & (fires["lat"].between(33, 39))].copy()

# 날짜 범위 필터
fires = fires[
    (fires["fire_date"] >= pd.to_datetime(EVAL_START)) &
    (fires["fire_date"] <= pd.to_datetime(EVAL_END))
].copy()

# 11~5월만 필터
fires = fires[fires["fire_date"].dt.month.isin(SEASON_MONTHS)].copy()

fires = fires.drop_duplicates(subset=["fire_date", "lon", "lat"]).reset_index(drop=True)

print("fire rows after 11~5 filter:", len(fires))
print("fire date range:", fires["fire_date"].min(), "~", fires["fire_date"].max())
print("month counts:")
print(fires["fire_date"].dt.month.value_counts().sort_index())
print("source counts:")
print(fires["source"].value_counts())

# =========================
# 6. 산불위험지수 ffdri 로드 후 pole 단위 집계
# =========================
print("\n▶ 산불위험지수 parquet 집계: 11~5월만")

try:
    import duckdb

    ffdri_path_sql = str(FFDRI_PATH).replace("'", "''")
    season_months_sql = ",".join(map(str, SEASON_MONTHS))

    query = f"""
    SELECT
        CAST(pole_id AS VARCHAR) AS pole_id,
        MAX(ffdri) AS max_ffdri,
        AVG(ffdri) AS mean_ffdri,
        SUM(CASE WHEN ffdri >= 50 THEN 1 ELSE 0 END) AS days_ge_50,
        SUM(CASE WHEN ffdri >= 85 THEN 1 ELSE 0 END) AS days_ge_85
    FROM read_parquet('{ffdri_path_sql}')
    WHERE CAST(date AS DATE) BETWEEN DATE '{EVAL_START}' AND DATE '{EVAL_END}'
      AND EXTRACT(month FROM CAST(date AS DATE)) IN ({season_months_sql})
    GROUP BY CAST(pole_id AS VARCHAR)
    """

    ffdri_agg = duckdb.query(query).to_df()

except Exception as e:
    print("duckdb 실패 → pandas로 진행:", e)

    ffdri = pd.read_parquet(FFDRI_PATH, columns=["pole_id", "date", "ffdri"])
    ffdri["pole_id"] = ffdri["pole_id"].astype(str)
    ffdri["date"] = pd.to_datetime(ffdri["date"], errors="coerce")
    ffdri["ffdri"] = pd.to_numeric(ffdri["ffdri"], errors="coerce")

    ffdri = ffdri[
        (ffdri["date"] >= pd.to_datetime(EVAL_START)) &
        (ffdri["date"] <= pd.to_datetime(EVAL_END))
    ].copy()

    # 11~5월만 필터
    ffdri = ffdri[ffdri["date"].dt.month.isin(SEASON_MONTHS)].copy()

    ffdri_agg = (
        ffdri.groupby("pole_id", as_index=False)
        .agg(
            max_ffdri=("ffdri", "max"),
            mean_ffdri=("ffdri", "mean"),
            days_ge_50=("ffdri", lambda x: int((x >= 50).sum())),
            days_ge_85=("ffdri", lambda x: int((x >= 85).sum())),
        )
    )

print("ffdri agg rows:", len(ffdri_agg))

# 모델 pole에 ffdri 붙이기
eval_base = pole.merge(ffdri_agg, on="pole_id", how="left")

eval_base["max_ffdri"] = eval_base["max_ffdri"].fillna(-999)
eval_base["mean_ffdri"] = eval_base["mean_ffdri"].fillna(-999)
eval_base["days_ge_50"] = eval_base["days_ge_50"].fillna(0).astype(int)
eval_base["days_ge_85"] = eval_base["days_ge_85"].fillna(0).astype(int)

# 산불위험지수 baseline
eval_base["ffdri_pred_50"] = (eval_base["max_ffdri"] >= 50).astype(int)
eval_base["ffdri_pred_85"] = (eval_base["max_ffdri"] >= 85).astype(int)

# 우리 모델
eval_base["model_pred"] = (eval_base["decision"] == 1).astype(int)

if "priority_inspection" in eval_base.columns:
    eval_base["priority_pred"] = (eval_base["priority_inspection"] == 1).astype(int)

print("ffdri >= 50 pred:", int(eval_base["ffdri_pred_50"].sum()))
print("ffdri >= 85 pred:", int(eval_base["ffdri_pred_85"].sum()))

# =========================
# 7. 공간 매칭: pole 주변 실제 화재 발생 여부
# =========================
print("\n▶ 공간 매칭 시작")

if len(fires) == 0:
    raise ValueError("11~5월 필터 후 실제 화재 데이터가 0건임. EVAL_START/EVAL_END 확인 필요.")

transformer = Transformer.from_crs("EPSG:4326", "EPSG:5179", always_xy=True)

pole_x, pole_y = transformer.transform(
    eval_base["lon"].to_numpy(),
    eval_base["lat"].to_numpy()
)

fire_x, fire_y = transformer.transform(
    fires["lon"].to_numpy(),
    fires["lat"].to_numpy()
)

pole_xy = np.column_stack([pole_x, pole_y])
fire_xy = np.column_stack([fire_x, fire_y])

tree = cKDTree(pole_xy)

all_metrics = []
event_metrics = []

for radius_m in RADIUS_LIST_M:
    print(f"\n--- radius = {radius_m}m ---")

    y_true = np.zeros(len(eval_base), dtype=np.int8)

    # 각 화재 지점 주변 pole을 positive로 표시
    fire_to_poles = tree.query_ball_point(fire_xy, r=radius_m)

    matched_fire_count = 0
    for idxs in fire_to_poles:
        if len(idxs) > 0:
            matched_fire_count += 1
            y_true[idxs] = 1

    eval_base[f"y_true_fire_{radius_m}m"] = y_true

    print("actual positive poles:", int(y_true.sum()))
    print("fire events matched to at least 1 pole:", matched_fire_count, "/", len(fires))

    methods = [
        ("FFD RI >= 50 위험기준", "ffdri_pred_50"),
        ("FFD RI >= 85 고위험기준", "ffdri_pred_85"),
        ("Our model decision", "model_pred"),
    ]

    if "priority_pred" in eval_base.columns:
        methods.append(("Our model priority_inspection", "priority_pred"))

    # pole-level metrics
    for name, col in methods:
        row = evaluate_metrics(
            name=name,
            y_true=eval_base[f"y_true_fire_{radius_m}m"],
            y_pred=eval_base[col]
        )
        row["radius_m"] = radius_m
        all_metrics.append(row)

    # event-level recall
    # 실제 화재 사건 주변에 예측위험 pole이 하나라도 있었는지
    for name, col in methods:
        pred_arr = eval_base[col].to_numpy().astype(bool)

        captured = 0
        valid_events = 0

        for idxs in fire_to_poles:
            if len(idxs) == 0:
                continue

            valid_events += 1

            if pred_arr[idxs].any():
                captured += 1

        event_metrics.append({
            "radius_m": radius_m,
            "model": name,
            "fire_events_total_11_5": len(fires),
            "fire_events_with_nearby_pole": valid_events,
            "captured_fire_events": captured,
            "event_recall": captured / valid_events if valid_events > 0 else 0,
        })

# =========================
# 8. 저장
# =========================
metrics_df = pd.DataFrame(all_metrics)
event_df = pd.DataFrame(event_metrics)

metrics_path = OUT_DIR / "pole_level_comparison_metrics_11_5.csv"
event_path = OUT_DIR / "event_level_fire_capture_11_5.csv"
eval_path = OUT_DIR / "eval_pole_level_with_labels_11_5.csv"

metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
event_df.to_csv(event_path, index=False, encoding="utf-8-sig")

save_cols = [
    "pole_id", "lon", "lat",
    "decision", "model_pred",
    "max_ffdri", "mean_ffdri", "days_ge_50", "days_ge_85",
    "ffdri_pred_50", "ffdri_pred_85",
]

if "priority_inspection" in eval_base.columns:
    save_cols += ["priority_inspection", "priority_pred"]

for radius_m in RADIUS_LIST_M:
    save_cols.append(f"y_true_fire_{radius_m}m")

eval_base[save_cols].to_csv(eval_path, index=False, encoding="utf-8-sig")

print("\n✅ 완료")
print("pole-level metrics:", metrics_path)
print("event-level capture:", event_path)
print("eval data:", eval_path)

print("\n=== Pole-level 성능 비교: 11~5월 ===")
print(metrics_df[[
    "radius_m", "model", "actual_1", "pred_1", "TP", "FP", "FN",
    "precision", "recall", "f1"
]])

print("\n=== Event-level 실제 화재 포착률: 11~5월 ===")
print(event_df)