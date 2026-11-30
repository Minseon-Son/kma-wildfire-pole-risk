from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import re

# =========================================================
# 경로 설정
# =========================================================
CODE_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/code")
RAW_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw")
PRE_DIR = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/01_preprocessed_data")

EXTRACT_SCRIPT = "extract_landcover_ratio_area_optimized_v2.py"


# =========================================================
# 파일 존재 확인
# =========================================================
def exists_nonempty(path: Path):
    if path.is_dir():
        return path.exists() and any(path.iterdir())
    return path.exists() and path.stat().st_size > 0


# =========================================================
# 단계별 완료 파일
# =========================================================
def output_of(step_name, year):
    # optimized extract도 최종 산출물은 pole_landcover_features_연도.csv
    if step_name == EXTRACT_SCRIPT:
        step_name = "extract_landcover_ratio_area.py"

    mapping = {
        "merge_landcover.py": PRE_DIR / f"landcover_{year}_detail_merged.gpkg",
        "landcover_point.py": PRE_DIR / f"pole_landcover_point_{year}.csv",
        "rasterize_landcover_class.py": PRE_DIR / f"landcover_class_{year}_90m.tif",
        "extract_landcover_ratio_area.py": PRE_DIR / f"pole_landcover_features_{year}.csv",
    }

    return mapping[step_name]


# =========================================================
# 임시 코드 폴더 만들기
# 원본 파일 안 건드림
# lc_schema.py의 YEAR만 바꿔서 실행
# =========================================================
def make_temp_code_dir(year):
    temp_dir = Path(tempfile.mkdtemp(prefix=f"lc_run_{year}_"))

    files_to_copy = [
        "lc_schema.py",
        "merge_landcover.py",
        "landcover_point.py",
        "rasterize_landcover_class.py",
        EXTRACT_SCRIPT,
    ]

    for fname in files_to_copy:
        src = CODE_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"파일 없음: {src}")
        shutil.copy2(src, temp_dir / fname)

    # lc_schema.py의 YEAR만 바꿈
    schema_path = temp_dir / "lc_schema.py"
    text = schema_path.read_text(encoding="utf-8")

    if re.search(r"^YEAR\s*=\s*\d+", text, flags=re.MULTILINE):
        text = re.sub(
            r"^YEAR\s*=\s*\d+",
            f"YEAR = {year}",
            text,
            flags=re.MULTILINE
        )
    else:
        raise ValueError("lc_schema.py 안에 YEAR = ... 줄이 없음")

    schema_path.write_text(text, encoding="utf-8")

    return temp_dir


# =========================================================
# step 실행
# =========================================================
def run_step(step_name, year):
    expected_output = output_of(step_name, year)

    if exists_nonempty(expected_output):
        print(f"[SKIP] {year} {step_name} -> 이미 완료")
        return

    print("\n" + "=" * 70)
    print(f"[RUN] {year} / {step_name}")
    print("=" * 70)

    temp_code_dir = make_temp_code_dir(year)

    try:
        result = subprocess.run(
            [sys.executable, str(temp_code_dir / step_name)],
            cwd=str(temp_code_dir)
        )

        if result.returncode != 0:
            raise RuntimeError(f"실행 실패: {year} / {step_name}")

        if exists_nonempty(expected_output):
            print(f"[DONE] {year} / {step_name}")
        else:
            raise RuntimeError(f"출력 파일이 생성되지 않음: {expected_output}")

    finally:
        shutil.rmtree(temp_code_dir, ignore_errors=True)


# =========================================================
# 지금 상황 기준 남은 작업
# 2017, 2023 제외
# =========================================================
jobs = {
    2019: [
        "rasterize_landcover_class.py",
        EXTRACT_SCRIPT,
    ],
    2021: [
        "landcover_point.py",
        "rasterize_landcover_class.py",
        EXTRACT_SCRIPT,
    ],
    2025: [
        "merge_landcover.py",
        "landcover_point.py",
        "rasterize_landcover_class.py",
        EXTRACT_SCRIPT,
    ],
}


# =========================================================
# 실행
# =========================================================
for year, steps in jobs.items():
    print("\n" + "#" * 70)
    print(f"{year} 남은 단계 시작")
    print("#" * 70)

    for step in steps:
        run_step(step, year)

    print(f"\n[YEAR DONE] {year}")

print("\n모든 남은 연도 작업 완료!")