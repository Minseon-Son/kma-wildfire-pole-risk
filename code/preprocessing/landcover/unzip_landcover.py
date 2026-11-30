from pathlib import Path
import zipfile

YEAR = 2023
ROOT = Path("/Users/sonminseon/Downloads/기상청빅콘테스트")
ZIP_DIR = ROOT / f"00_raw/토지피복_{2021}_세분류"
OUT_DIR = ROOT / f"00_raw/토지피복_{2021}_세분류_unzip"

OUT_DIR.mkdir(parents=True, exist_ok=True)
zips = sorted(ZIP_DIR.glob("*.zip"))
print("zip 개수:", len(zips))

for i, z in enumerate(zips, 1):
    target = OUT_DIR / z.stem
    target.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(z, "r") as zip_ref:
            zip_ref.extractall(target)
        print(f"[{i}/{len(zips)}] 압축해제 완료: {z.name}")
    except Exception as e:
        print(f"[{i}/{len(zips)}] 압축해제 실패: {z.name} / {e}")

print("전체 완료:", OUT_DIR)
