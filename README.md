# 전신주 단위 산불 위험 예측 (2026 기상청 빅데이터 콘테스트)

전국 전신주 약 139만 개(1,387,831개)를 하나씩 분석 단위로 삼아, 산불 위험(FFDRI ≥ 80)을 예측한 프로젝트입니다. 각 전신주에 토지피복·임상도·DEM 지형·등산로·기상(ASOS) 데이터를 공간 결합해 피처를 만들었고, 모델은 LightGBM을 썼습니다.

> 데이터(원천 약 78GB, 정제본 약 10GB)는 용량 때문에 저장소에 넣지 않았습니다.

## 폴더 구조

```
code/
├── lc_schema.py                        # 토지피복 L3 → 21개 클래스 매핑, 버퍼 설정
├── unzip_landcover.py                  # 도엽 zip 일괄 해제
├── merge_landcover.py                  # 도엽 shp → 연도별 gpkg 병합
├── rasterize_landcover_class.py        # 90m 클래스 래스터 생성
├── landcover_point.py                  # 전신주 지점 토지피복 매칭
├── extract_landcover_ratio_area_optimized_v2.py  # 100m~5km 버퍼 비율·면적 (convolution)
├── run_remaining_landcover.py          # 연도별 배치 실행
├── terrain.py / check_terrain_feature.py         # DEM 파생 지형 피처 19종 + 검증
├── forest_features.py / 임상지수.py     # 임상도 기반 산림구조 피처
├── trail_feature.py                    # 등산로 거리·개수·밀도
├── 비교.py                              # 실제 산불 이력 기준, FFDRI baseline과 비교 (11~5월)
├── modeling/
│   ├── model_a_annual.py               # Model A: 연간 전신주 위험 예측
│   └── model_b_daily_weather.py        # Model B: 일 단위 기상 조건부 위험 예측
├── streamlit/                          # 앱용 경량 샘플 생성
└── 기존/                                # 이전 버전 스크립트
docs/                                   # 모델 지표, 피처 중요도, 실행 로그
```

## 결과 (TEST 2023)

| 모델 | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Model A (연간) | 0.669 | 0.894 | 0.858 | 0.927 | 0.891 |
| Model B (일 단위) | 0.962 | 0.652 | 0.332 | 0.854 | 0.479 |

## 참고

- 스크립트 안의 경로는 작업 당시 경로(`~/Downloads/...`)로 하드코딩되어 있습니다. 다시 실행하려면 경로를 고쳐야 합니다.
- 원천 데이터 출처: 환경부 토지피복지도(세분류), 산림청 임상도(1:5,000), 국토지리정보원 DEM, 기상청 ASOS
