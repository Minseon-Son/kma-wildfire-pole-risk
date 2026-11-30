import pandas as pd
import numpy as np

YEAR = 2023

L3_NAME_MAP = {
    "111": "단독주거시설", "112": "공동주거시설", "121": "공업시설", "131": "상업업무시설",
    "132": "혼합지역", "141": "문화체육휴양시설", "151": "공항", "152": "항만",
    "153": "철도", "154": "도로", "155": "기타 교통통신시설", "161": "환경기초시설",
    "162": "교육행정시설", "163": "기타 공공시설",
    "211": "경지정리가 된 논", "212": "경지정리가 안 된 논", "221": "경지정리가 된 밭",
    "222": "경지정리가 안 된 밭", "231": "시설재배지", "241": "과수원", "251": "목장양식장",
    "252": "기타재배지",
    "311": "활엽수림", "321": "침엽수림", "331": "혼효림",
    "411": "자연초지", "421": "골프장", "422": "묘지", "423": "기타초지",
    "511": "내륙습지", "521": "갯벌", "522": "염전",
    "611": "해변", "612": "강기슭", "613": "암벽바위", "621": "채광지역",
    "622": "운동장", "623": "기타나지",
    "711": "하천", "712": "호소", "721": "해양수",
}

# 빨간색 칠한 애들: 기존 그룹으로 묶지 않고 독립 class로 둠
INDEPENDENT_CLASS_MAP = {
    "111": "l3_111_single_residential",
    "112": "l3_112_multi_residential",
    "121": "l3_121_industrial_facility",
    "131": "l3_131_commercial_business",
    "132": "l3_132_mixed_area",
    "141": "l3_141_culture_recreation",
    "154": "l3_154_road",
    "155": "l3_155_other_transport_comm",
    "311": "l3_311_broadleaf_forest",
    "321": "l3_321_coniferous_forest",
    "331": "l3_331_mixed_forest",
    "421": "l3_421_golf_course",
    "422": "l3_422_cemetery",
}

# 안 칠한 애들: 기존 그룹 유지
GROUP_MAP = {
    "151": "transport_infra", "152": "transport_infra", "153": "transport_infra",
    "161": "urban_facility", "162": "urban_facility", "163": "urban_facility",
    "211": "agriculture", "212": "agriculture", "221": "agriculture", "222": "agriculture",
    "231": "agriculture", "241": "agriculture", "251": "agriculture", "252": "agriculture",
    "411": "grass", "423": "grass",
    "511": "wetland", "521": "wetland", "522": "wetland",
    "611": "bareland", "612": "bareland", "613": "bareland", "621": "bareland",
    "622": "bareland", "623": "bareland",
    "711": "water", "712": "water", "721": "water",
}

# raster에 들어갈 최종 class 순서. 0은 nodata.
CLASS_NAMES = [
    "l3_111_single_residential",
    "l3_112_multi_residential",
    "l3_121_industrial_facility",
    "l3_131_commercial_business",
    "l3_132_mixed_area",
    "l3_141_culture_recreation",
    "l3_154_road",
    "l3_155_other_transport_comm",
    "l3_311_broadleaf_forest",
    "l3_321_coniferous_forest",
    "l3_331_mixed_forest",
    "l3_421_golf_course",
    "l3_422_cemetery",
    "transport_infra",
    "urban_facility",
    "agriculture",
    "grass",
    "wetland",
    "bareland",
    "water",
    "other",
]

CLASS_TO_CODE = {name: i + 1 for i, name in enumerate(CLASS_NAMES)}
CODE_TO_CLASS = {v: k for k, v in CLASS_TO_CODE.items()}
CODE_TO_CLASS[0] = "nodata"

BUFFER_LIST = [100, 500, 1000, 3000, 5000]
BUFFER_LABELS = {
    100: "100m",
    500: "500m",
    1000: "1km",
    3000: "3km",
    5000: "5km",
}


def clean_code(x):
    if pd.isna(x):
        return np.nan
    return str(x).strip().replace(".0", "").zfill(3)


def landcover_class(code):
    code = clean_code(code)
    if pd.isna(code):
        return np.nan
    if code in INDEPENDENT_CLASS_MAP:
        return INDEPENDENT_CLASS_MAP[code]
    if code in GROUP_MAP:
        return GROUP_MAP[code]
    return "other"


def landcover_class_code(code):
    cls = landcover_class(code)
    if pd.isna(cls):
        return 0
    return CLASS_TO_CODE.get(cls, CLASS_TO_CODE["other"])
