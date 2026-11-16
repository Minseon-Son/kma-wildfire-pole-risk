from pathlib import Path
import zipfile

zip_dir = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/토지피복_2023_세분류")
out_dir = Path("/Users/sonminseon/Downloads/기상청빅콘테스트/00_raw/토지피복_2023_세분류_unzip")

out_dir.mkdir(parents=True, exist_ok=True)

zips = list(zip_dir.glob("*.zip"))
print("zip 개수:", len(zips))

for i, z in enumerate(zips, 1):
    target = out_dir / z.stem
    target.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(z, "r") as zip_ref:
            zip_ref.extractall(target)
        print(f"[{i}/{len(zips)}] 압축해제 완료: {z.name}")
    except Exception as e:
        print(f"[{i}/{len(zips)}] 압축해제 실패: {z.name} / {e}")

print("전체 완료")