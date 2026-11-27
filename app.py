"""가공식품 당류 체크 서비스 (CLI 응용 SW).

model.py 가 만들어 둔 모델 파일(models/sugar_model.joblib)을 불러와서 쓴다.
실행:  python app.py   (먼저 python model.py 로 모델을 만들어 둘 것)

세부 기능
  1. 당류 예측            : 영양성분을 입력하면 저장된 모델로 당류(g)를 예측
  2. WHO 기준 대비 계산   : 예측한 당류가 하루 권고 상한의 몇 %인지 계산
  3. 대안 제품 + 레시피   : 당류가 낮은 비슷한 제품과 비슷한 맛의 저당 레시피 추천
"""
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import INPUT_COLUMNS  # joblib 모델을 불러올 때 features.py 가 필요하다

MODEL_PATH = Path("models/sugar_model.joblib")
META_PATH = Path("models/meta.json")
REPORT_PATH = Path("models/model_report.json")
CATALOG_PATH = Path("data/processed_food.csv")
RECIPE_PATH = Path("recipes.json")

# WHO 권고: 유리당(free sugars) 섭취를 하루 총 에너지의 10% 미만(강한 권고),
# 가능하면 5% 미만(조건부 권고)으로 줄일 것. 당류 1g = 4kcal 로 계산한다.
WHO_STRONG_PCT = 10
WHO_CONDITIONAL_PCT = 5
KCAL_PER_G_SUGAR = 4
DEFAULT_DAILY_KCAL = 2000
GRAMS_PER_TEASPOON = 4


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
# 기능 2: WHO 하루 당류 기준 대비 계산
# ---------------------------------------------------------------------
def calc_who_intake(sugar_per_100: float, amount: float, daily_kcal: float,
                    eaten_today_g: float = 0.0) -> dict:
    """먹은 양에 들어 있는 당류가 WHO 하루 권고 상한의 몇 %인지 계산한다."""
    intake = sugar_per_100 * amount / 100                       # 이번에 먹는 당류(g)
    total = intake + eaten_today_g                              # 오늘 이미 먹은 당류 포함
    limit10 = daily_kcal * WHO_STRONG_PCT / 100 / KCAL_PER_G_SUGAR       # 10% 상한(g)
    limit5 = daily_kcal * WHO_CONDITIONAL_PCT / 100 / KCAL_PER_G_SUGAR   # 5% 상한(g)
    return {
        "intake_g": intake, "total_g": total,
        "limit10_g": limit10, "limit5_g": limit5,
        "pct10": total / limit10 * 100, "pct5": total / limit5 * 100,
        "teaspoons": intake / GRAMS_PER_TEASPOON,
    }


def judge_who(result: dict) -> str:
    if result["total_g"] <= result["limit5_g"]:
        return "양호: 하루 5% 권고 이내입니다."
    if result["total_g"] <= result["limit10_g"]:
        return "주의: 5% 권고는 넘었지만 10% 상한 이내입니다."
    return "초과: 하루 10% 상한을 넘었습니다. 오늘 남은 식사의 당류를 줄여 보세요."


def percent_bar(pct: float, width: int = 20) -> str:
    filled = min(int(pct / 100 * width), width)
    return "█" * filled + "░" * (width - filled)


def feature_who_check(session: dict):
    print("\n=== 기능 2. WHO 하루 당류 기준 대비 계산 ===")
    if session["product"] is None:
        print("먼저 기능 1 로 제품의 당류를 예측해 주세요.")
        return
    product, sugar = session["product"], session["sugar"]
    unit = amount_unit(product)
    print(f"대상 제품: {product['식품명']}  (예상 당류 {sugar:.1f} g / {product['영양성분함량기준량']})")

    amount = ask_number(f"이번에 먹을(마실) 양 ({unit})")
    daily_kcal = ask_number(f"하루 총 섭취 열량(kcal), 기본 {DEFAULT_DAILY_KCAL}", optional=True)
    daily_kcal = daily_kcal if daily_kcal else DEFAULT_DAILY_KCAL
    eaten = ask_number("오늘 이미 먹은 당류(g)", optional=True) or 0.0

    r = calc_who_intake(sugar, amount, daily_kcal, eaten)
    print("\n" + "-" * 52)
    print(f" 이번 섭취 당류: 약 {r['intake_g']:.1f} g (설탕 약 {r['teaspoons']:.1f} 티스푼)")
    if eaten:
        print(f" 오늘 누적 당류: 약 {r['total_g']:.1f} g")
    print(f" 하루 {daily_kcal:.0f} kcal 기준")
    print(f"  · 10% 상한 {r['limit10_g']:.0f} g  [{percent_bar(r['pct10'])}] {r['pct10']:.0f}%")
    print(f"  · 5% 권고  {r['limit5_g']:.0f} g  [{percent_bar(r['pct5'])}] {r['pct5']:.0f}%")
    print(f" 판정: {judge_who(r)}")
    remain = r["limit10_g"] - r["total_g"]
    if remain > 0:
        print(f" 10% 상한까지 남은 양: {remain:.1f} g")
    print("-" * 52)
    print(" ※ WHO 권고는 '유리당(첨가당 등)' 기준입니다. 이 앱은 제품의 전체 당류로")
    print("   계산하므로 참고용으로만 활용해 주세요.")


# ---------------------------------------------------------------------
# 기능 3: 당류 낮은 대안 제품 + 비슷한 맛의 저당 레시피
# ---------------------------------------------------------------------
TASTES = ["상큼", "달콤", "고소", "크리미", "매콤", "짭짤"]

# 앞에 있는 맛일수록 우선한다. 제품 이름에 단어가 들어 있으면 그 맛으로 본다.
TASTE_KEYWORDS = [
    ("상큼", ["레몬", "라임", "유자", "오렌지", "귤", "자몽", "청포도", "베리", "딸기",
             "사과", "키위", "매실", "석류", "에이드", "탄산", "토마토"]),
    ("매콤", ["매운", "불닭", "고추", "마라", "칠리", "떡볶이", "김치", "청양", "양념"]),
    ("고소", ["땅콩", "견과", "아몬드", "호두", "참깨", "누룽지", "옥수수", "곡물", "현미", "두유", "콩"]),
    ("크리미", ["치즈", "크림", "우유", "라떼", "밀크", "푸딩", "아이스크림", "버터", "요거트", "요구르트", "마요"]),
    ("달콤", ["초코", "초콜릿", "카라멜", "캐러멜", "꿀", "케이크", "쿠키", "젤리", "캔디",
             "사탕", "마시멜로", "시럽", "바닐라", "파이", "도넛", "와플"]),
    ("짭짤", ["치킨", "햄", "소시지", "감자", "칩", "스낵", "오징어", "육포", "새우",
             "과자", "크래커", "라면", "소스", "김"]),
]
# 이름에서 맛을 못 찾았을 때, 단 음식 계열이면 '달콤', 아니면 '짭짤'로 본다
SWEET_GROUPS = {"과자류·빵류 또는 떡류", "빙과류", "코코아가공품류 또는 초콜릿류",
                "음료류", "잼류", "당류", "벌꿀 및 화분가공 식품류"}

_catalog = None  # 제품 데이터는 처음 필요할 때 한 번만 읽는다


def detect_taste(name: str, group: str) -> str:
    """제품 이름의 단어로 맛 느낌을 규칙 기반으로 추정한다. 단어가 없으면 분류로 정한다."""
    for taste, words in TASTE_KEYWORDS:
        if any(word in name for word in words):
            return taste
    return "달콤" if group in SWEET_GROUPS else "짭짤"


def load_catalog() -> pd.DataFrame:
    """대안 제품을 찾을 제품 목록(식약처 가공식품 데이터)을 읽는다."""
    global _catalog
    if _catalog is None:
        cols = ["식품명", "제조사명", "영양성분함량기준량", "식품대분류명",
                "대표식품명", "에너지(kcal)", "당류(g)"]
        df = pd.read_csv(CATALOG_PATH, encoding="cp949", usecols=cols, low_memory=False)
        df = df[df["영양성분함량기준량"].isin(["100g", "100ml"])]
        df = df.dropna(subset=["식품명", "에너지(kcal)", "당류(g)"])
        df = df[df["에너지(kcal)"] > 0]
        df["제조사명"] = df["제조사명"].fillna("")
        _catalog = df.drop_duplicates(subset=["식품명", "에너지(kcal)", "당류(g)"]).reset_index(drop=True)
    return _catalog


def find_alternatives(catalog: pd.DataFrame, product: dict, sugar: float,
                      taste: str, n: int = 3) -> pd.DataFrame:
    """같은 종류이면서 열량이 비슷하고 당류가 40% 이상 낮은 제품을, 같은 맛 느낌 우선으로 찾는다."""
    pool = catalog[(catalog["영양성분함량기준량"] == product["영양성분함량기준량"])
                   & (catalog["식품대분류명"] == product["식품대분류명"])]
    kind = product["대표식품명"]
    if kind != "모름" and (pool["대표식품명"] == kind).sum() >= 10:
        pool = pool[pool["대표식품명"] == kind]          # 같은 종류가 충분하면 그 안에서만 찾는다

    energy = product["에너지(kcal)"]
    pool = pool[pool["에너지(kcal)"].between(energy * 0.5, energy * 1.5)]
    # 당류 0 g 은 '표시 누락'일 수 있어(데이터의 약 16%) 추천에서 제외하고, 40% 이상 낮은 제품만 남긴다
    pool = pool[(pool["당류(g)"] > 0) & (pool["당류(g)"] <= sugar * 0.6)]
    pool = pool[pool["식품명"].str.strip() != product["식품명"].strip()]
    if pool.empty:
        return pool

    pool = pool.copy()
    pool["맛"] = [detect_taste(n_, g_) for n_, g_ in zip(pool["식품명"], pool["식품대분류명"])]
    pool["같은맛"] = pool["맛"] == taste
    pool["열량차"] = (pool["에너지(kcal)"] - energy).abs() / max(energy, 1)
    # 같은 맛 느낌을 먼저, 그다음 열량이 비슷한 순(= 비슷한 제품), 같으면 당류가 낮은 순
    pool = pool.sort_values(["같은맛", "열량차", "당류(g)"], ascending=[False, True, True])
    return pool.drop_duplicates("식품명").head(n)


def confirm_taste(detected: str) -> str:
    print(f"\n이 제품의 맛 느낌을 '{detected}'(으)로 추정했어요.")
    for i, taste in enumerate(TASTES, start=1):
        print(f"  {i}. {taste}")
    text = input("다른 맛으로 바꾸려면 번호 입력 (그대로면 엔터): ").strip()
    if text.isdigit() and 1 <= int(text) <= len(TASTES):
        return TASTES[int(text) - 1]
    return detected


def print_recipe(recipe: dict):
    print(f"\n  ■ {recipe['name']}")
    print(f"    {recipe['why']}")
    print("    재료: " + ", ".join(recipe["ingredients"]))
    for i, step in enumerate(recipe["steps"], start=1):
        print(f"    {i}) {step}")


def feature_recommend(session: dict):
    print("\n=== 기능 3. 당류 낮은 대안 제품 + 비슷한 맛 레시피 ===")
    if session["product"] is None:
        print("먼저 기능 1 로 제품의 당류를 예측해 주세요.")
        return
    product, sugar = session["product"], session["sugar"]
    unit = product["영양성분함량기준량"]

    taste = detect_taste(product["식품명"], product["식품대분류명"])
    taste = confirm_taste(taste)

    print(f"\n[대안 제품] '{product['식품명']}' (예상 당류 {sugar:.1f} g / {unit}) 보다 당류가 낮은 비슷한 제품")
    alts = find_alternatives(load_catalog(), product, sugar, taste)
    if alts.empty:
        print("  조건에 맞는 대안 제품을 찾지 못했어요. (이미 당류가 낮은 편일 수 있어요)")
    else:
        for _, row in alts.iterrows():
            cut = (sugar - row["당류(g)"]) / sugar * 100 if sugar > 0 else 0
            maker = f" ({row['제조사명']})" if row["제조사명"] else ""
            print(f"  · {row['식품명']}{maker}")
            print(f"      당류 {row['당류(g)']:.1f} g / {unit}  (약 {cut:.0f}% 낮음), 에너지 {row['에너지(kcal)']:.0f} kcal")
        print("  ※ 대안 제품의 당류는 식약처 데이터의 표시값이에요. 구매 전 라벨을 확인해 주세요.")

    recipes = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    print(f"\n[{taste}한 맛을 즐기는 저당 레시피]")
    for recipe in random.sample(recipes[taste], k=min(2, len(recipes[taste]))):
        print_recipe(recipe)
    print("\n ※ 레시피는 일반적인 조리법을 바탕으로 한 예시이며, 건강 상태에 따른 식단은 전문가와 상의하세요.")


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
        print("\n[메뉴]  1. 당류 예측   2. WHO 기준 계산   3. 대안·레시피   0. 종료")
        choice = input("선택: ").strip()
        if choice == "1":
            session["product"], session["sugar"] = feature_predict_sugar(model, meta, report)
        elif choice == "2":
            feature_who_check(session)
        elif choice == "3":
            feature_recommend(session)
        elif choice == "0":
            print("이용해 주셔서 감사합니다.")
            break
        else:
            print("  ! 메뉴에 있는 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()
