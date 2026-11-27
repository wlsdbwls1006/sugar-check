"""가공식품 당류 체크 서비스 (CLI 응용 SW).

model.py 가 만들어 둔 모델 파일(models/sugar_model.joblib)을 불러와서 쓴다.
실행:  python app.py   (먼저 python model.py 로 모델을 만들어 둘 것)

세부 기능
  1. 당류 예측            : 영양성분을 입력하면 저장된 모델로 당류(g)를 예측
  2. WHO 기준 대비 계산   (다음 커밋)
  3. 대안 제품 + 레시피   (다음 커밋)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import INPUT_COLUMNS  # joblib 모델을 불러올 때 features.py 가 필요하다

MODEL_PATH = Path("models/sugar_model.joblib")
META_PATH = Path("models/meta.json")
REPORT_PATH = Path("models/model_report.json")


# ---------------------------------------------------------------------
# 공통 도구: 모델 불러오기, 입력 받기
# ---------------------------------------------------------------------
def load_artifacts():
    """저장해 둔 모델·메뉴 목록·성능 기록을 불러온다 (학습은 하지 않는다)."""
    if not MODEL_PATH.exists():
        sys.exit("모델 파일이 없습니다. 먼저 'python model.py' 를 실행해 주세요.")
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return model, meta, report


def ask_text(prompt: str) -> str:
    return input(f"{prompt}: ").strip()


def ask_number(prompt: str, optional: bool = False):
    """0 이상의 숫자를 입력받는다. optional=True 이면 엔터로 건너뛸 수 있다."""
    hint = " (모르면 엔터)" if optional else ""
    while True:
        text = input(f"{prompt}{hint}: ").strip().replace(",", "")
        if text == "" and optional:
            return None
        try:
            value = float(text)
            if value >= 0:
                return value
        except ValueError:
            pass
        print("  ! 0 이상의 숫자로 입력해 주세요.")


def choose(prompt: str, options: list, allow_unknown: bool = False):
    """번호 목록을 보여 주고 하나를 고르게 한다. 모름(0)을 허용하면 None 을 돌려준다."""
    print(f"\n{prompt}")
    for i, option in enumerate(options, start=1):
        print(f"  {i:>2}. {option}")
    if allow_unknown:
        print("   0. 모르겠음")
    while True:
        text = input("번호 선택: ").strip()
        if text.isdigit():
            n = int(text)
            if allow_unknown and n == 0:
                return None
            if 1 <= n <= len(options):
                return options[n - 1]
        print("  ! 목록에 있는 번호를 입력해 주세요.")


def amount_unit(product: dict) -> str:
    """기준량이 100g 이면 'g', 100ml 이면 'ml'."""
    return "ml" if product["영양성분함량기준량"] == "100ml" else "g"


# ---------------------------------------------------------------------
# 기능 1: 당류 예측
# ---------------------------------------------------------------------
def predict_sugar(model, product: dict) -> float:
    """제품 정보(dict)를 받아 당류(g, 기준량 당)를 예측한다. 기능 2·3 에서도 재사용한다."""
    row = pd.DataFrame([product], columns=INPUT_COLUMNS)
    pred = float(model.predict(row)[0])
    # 당류는 음수일 수 없고, 탄수화물보다 많을 수도 없다
    return float(np.clip(pred, 0, product["탄수화물(g)"]))


def read_product(meta: dict) -> dict:
    """사용자에게 제품 정보를 물어서 모델 입력 형태(dict)로 만든다."""
    name = ask_text("제품 이름 (예: 초코칩 쿠키)")
    unit = choose("영양성분표가 어떤 기준으로 적혀 있나요?", ["100g", "100ml"])
    group = choose("식품 대분류를 골라 주세요.", list(meta["hierarchy"]))
    kind = choose(f"[{group}] 안에서 가장 가까운 종류를 골라 주세요.",
                  meta["hierarchy"][group], allow_unknown=True)

    print(f"\n영양성분을 {unit} 기준으로 입력해 주세요. (당류는 입력하지 않습니다)")
    energy = ask_number("에너지(kcal)")
    protein = ask_number("단백질(g)")
    fat = ask_number("지방(g)")
    carb = ask_number("탄수화물(g)")
    sodium = ask_number("나트륨(mg)")
    chol = ask_number("콜레스테롤(mg) - 표시가 없으면 0 입력")
    sat_fat = ask_number("포화지방산(g) - 표시가 없으면 0 입력")
    trans_fat = ask_number("트랜스지방산(g) - 표시가 없으면 0 입력")
    weight = ask_number("제품 총 중량(g 또는 ml)", optional=True)

    return {
        "식품명": name, "영양성분함량기준량": unit,
        "식품대분류명": group, "대표식품명": kind if kind else "모름",
        "에너지(kcal)": energy, "단백질(g)": protein, "지방(g)": fat,
        "탄수화물(g)": carb, "나트륨(mg)": sodium, "콜레스테롤(mg)": chol,
        "포화지방산(g)": sat_fat, "트랜스지방산(g)": trans_fat,
        "중량(g)": np.nan if weight is None else weight,
    }


def feature_predict_sugar(model, meta: dict, report: dict):
    print("\n=== 기능 1. 당류 예측 ===")
    product = read_product(meta)
    sugar = predict_sugar(model, product)
    error = report["test_mae"]
    print("\n" + "-" * 44)
    print(f" '{product['식품명']}' 의 예상 당류: {product['영양성분함량기준량']} 당 약 {sugar:.1f} g")
    print(f" (이 모델의 평균 오차는 약 ±{error:.1f} g 입니다)")
    print("-" * 44)
    if product["대표식품명"] == "모름":
        print(" ※ 식품 종류를 모르면 오차가 커질 수 있어요. 가능하면 종류를 골라 주세요.")
    return product, sugar





# ---------------------------------------------------------------------
# 메인 메뉴
# ---------------------------------------------------------------------
def main():
    model, meta, report = load_artifacts()
    session = {"product": None, "sugar": None}   # 기능 1 의 결과를 기능 2·3 이 이어서 쓴다
    print("=" * 44)
    print("  가공식품 당류 체크 서비스")
    print("=" * 44)
    while True:
        print("\n[메뉴]  1. 당류 예측   0. 종료")
        choice = input("선택: ").strip()
        if choice == "1":
            session["product"], session["sugar"] = feature_predict_sugar(model, meta, report)
        elif choice == "0":
            print("이용해 주셔서 감사합니다.")
            break
        else:
            print("  ! 메뉴에 있는 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()
