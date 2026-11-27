"""model.py 와 app.py 가 함께 쓰는 전처리 모듈.

joblib 으로 저장한 파이프라인은 '함수 이름'만 기억하고 있다가 불러올 때 다시 찾는다.
그래서 전처리 함수를 model.py 안에 두면 app.py 에서 모델을 불러올 때 에러가 난다.
→ 두 파일이 모두 import 할 수 있도록 이 파일로 분리했다.
"""
import re

import pandas as pd

# ---- 컬럼 이름 ---------------------------------------------------------
TARGET = "당류(g)"                      # 예측 대상
TEXT_COL = "식품명"                      # 제품 이름 (텍스트 특징으로 사용)
UNIT_COL = "영양성분함량기준량"           # '100g' 또는 '100ml'
CAT_COLS = ["식품대분류명", "대표식품명"]   # 범주형 특징
NUM_COLS = [                            # 숫자형 특징 (모두 결측 0%인 컬럼만 사용)
    "에너지(kcal)", "단백질(g)", "지방(g)", "탄수화물(g)",
    "나트륨(mg)", "콜레스테롤(mg)", "포화지방산(g)", "트랜스지방산(g)",
]
# 선택 입력 컬럼: 비어 있어도(NaN) 예측할 수 있다 (제품 총 중량, g 또는 ml 숫자)
WEIGHT_COL = "중량(g)"
OPTIONAL_NUM_COLS = [WEIGHT_COL]
# 우리가 새로 만드는 특징
RATIO_COLS = ["carb_ratio", "fat_ratio", "prot_ratio", "na_per_kcal"]
EXTRA_NUM_COLS = ["is_ml"] + RATIO_COLS
NAME_CLEAN_COL = "name_clean"

# 모델에 넣어야 하는 '원본' 입력 컬럼 (app.py 가 이 형태로 DataFrame 을 만든다)
INPUT_COLUMNS = [TEXT_COL, UNIT_COL] + CAT_COLS + NUM_COLS + OPTIONAL_NUM_COLS


def parse_amount(text) -> float:
    """'250g', '500ml' 같은 문자열에서 숫자만 꺼낸다. 없으면 NaN."""
    m = re.search(r"\d+(?:\.\d+)?", str(text).replace(",", ""))
    return float(m.group()) if m else float("nan")


def clean_name(name: str) -> str:
    """식품명에서 한자·특수문자를 제거한다 (예: '痲마한맛' → ' 마한맛')."""
    return re.sub(r"[^0-9A-Za-z가-힣\s]", " ", str(name)).strip()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """원본 입력 → 파생 특징을 추가한 DataFrame."""
    df = df.copy()
    energy = df["에너지(kcal)"].clip(lower=1)           # 0으로 나누기 방지
    df["is_ml"] = (df[UNIT_COL] == "100ml").astype(int)  # 음료 등 액체 여부
    df["carb_ratio"] = df["탄수화물(g)"] * 4 / energy     # 에너지 중 탄수화물 비중
    df["fat_ratio"] = df["지방(g)"] * 9 / energy
    df["prot_ratio"] = df["단백질(g)"] * 4 / energy
    df["na_per_kcal"] = df["나트륨(mg)"] / energy
    df[NAME_CLEAN_COL] = df[TEXT_COL].fillna("").map(clean_name)
    return df
