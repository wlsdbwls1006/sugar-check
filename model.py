"""가공식품 당류(g) 예측 모델 생성 코드.

실행:  python model.py
결과:  models/sugar_model.joblib  (학습된 전체 파이프라인)
       models/model_report.json    (성능 비교표 등 보고서용 기록)
       models/meta.json            (앱이 쓸 범주 목록)
"""
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from features import (CAT_COLS, EXTRA_NUM_COLS, INPUT_COLUMNS, NAME_CLEAN_COL,
                      NUM_COLS, OPTIONAL_NUM_COLS, TARGET, UNIT_COL, WEIGHT_COL,
                      add_features, parse_amount)

warnings.filterwarnings("ignore")

DATA_PATH = Path("data/processed_food.csv")
MODEL_DIR = Path("models")
RANDOM_STATE = 42
N_SVD = 100  # 식품명 텍스트를 압축할 차원 수
N_ITER = int(os.environ.get("N_ITER", 12))  # 하이퍼파라미터 탐색 횟수 (빠르게 확인만 하려면 N_ITER=2)


# ---------------------------------------------------------------------
# 1. 데이터 불러오기 + 정제
# ---------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="cp949", low_memory=False)  # 파일이 cp949 인코딩
    n0 = len(df)

    df = df[df[UNIT_COL].isin(["100g", "100ml"])]            # 기준량이 다른 행 제외
    df = df[df["에너지(kcal)"] > 0]                           # 에너지 0 = 입력 오류 가능성
    df = df.drop_duplicates(                                  # 같은 제품이 중복 등록된 행 제거
        subset=["식품명", "에너지(kcal)", "당류(g)", "탄수화물(g)", "나트륨(mg)"])
    df = df[df[TARGET] <= df["탄수화물(g)"] + 1e-9]           # 당류 > 탄수화물은 논리 오류
    df[WEIGHT_COL] = df["식품중량"].map(parse_amount)          # '250g' → 250 (없으면 NaN)
    required = [c for c in INPUT_COLUMNS if c not in OPTIONAL_NUM_COLS]
    df = df.dropna(subset=required + [TARGET]).reset_index(drop=True)

    print(f"[데이터] {n0:,}행 → 정제 후 {len(df):,}행")
    return df


# ---------------------------------------------------------------------
# 2. 전처리 파이프라인 (kind 에 따라 범주형 처리 방식을 바꾼다)
# ---------------------------------------------------------------------
def make_preprocessor(kind: str) -> Pipeline:
    """kind: 'linear'(원-핫+표준화) | 'tree'(순서 인코딩) | 'hgb'(순서 인코딩+범주형 지정)"""
    num_cols = NUM_COLS + OPTIONAL_NUM_COLS + EXTRA_NUM_COLS
    text = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2),
                                  min_df=5, max_features=8000)),
        ("svd", TruncatedSVD(N_SVD, random_state=RANDOM_STATE)),
    ])
    if kind == "linear":
        cat = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)
        num = Pipeline([("imputer", SimpleImputer(strategy="median")),  # 빈 중량은 중앙값으로
                        ("scaler", StandardScaler())])
    else:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                             min_frequency=5)
        num = "passthrough"

    ct = ColumnTransformer(
        [("num", num, num_cols), ("cat", cat, CAT_COLS), ("txt", text, NAME_CLEAN_COL)],
        sparse_threshold=0,
    )
    return Pipeline([("features", FunctionTransformer(add_features)), ("columns", ct)])


def make_model(kind: str, regressor) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(kind)), ("reg", regressor)])


def hgb(**kw) -> HistGradientBoostingRegressor:
    """범주형 컬럼(전처리 후 num 개수 뒤 2개)을 HGB 에 알려 준다."""
    n_num = len(NUM_COLS) + len(OPTIONAL_NUM_COLS) + len(EXTRA_NUM_COLS)
    cat_idx = list(range(n_num, n_num + len(CAT_COLS)))
    return HistGradientBoostingRegressor(categorical_features=cat_idx,
                                         random_state=RANDOM_STATE, **kw)


# ---------------------------------------------------------------------
# 3. 알고리즘 비교 (3-fold 교차검증, 학습 데이터만 사용)
# ---------------------------------------------------------------------
def compare_models(X_train, y_train) -> pd.DataFrame:
    candidates = {
        "Ridge (선형 회귀, 기준선)": make_model("linear", Ridge(alpha=1.0)),
        "RandomForest": make_model("tree", RandomForestRegressor(
            n_estimators=60, max_features=0.5, min_samples_leaf=3, n_jobs=-1,
            random_state=RANDOM_STATE)),
        "HistGradientBoosting": make_model("hgb", hgb(max_iter=300, learning_rate=0.08)),
        "HistGradientBoosting + log(y)": make_model("hgb", TransformedTargetRegressor(
            regressor=hgb(max_iter=300, learning_rate=0.08),
            func=np.log1p, inverse_func=np.expm1)),
    }
    rows = []
    for name, model in candidates.items():
        t = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=3, scoring="r2")
        rows.append({"model": name, "cv_r2_mean": scores.mean(), "cv_r2_std": scores.std(),
                     "sec": time.time() - t})
        print(f"  {name:<32} R² = {scores.mean():.3f} ± {scores.std():.3f}  ({rows[-1]['sec']:.0f}s)")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 4. 하이퍼파라미터 튜닝 (가장 유망한 HistGradientBoosting 대상)
# ---------------------------------------------------------------------
def tune(X_train, y_train, use_log: bool):
    reg = hgb()
    prefix = "reg__"
    if use_log:
        reg = TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)
        prefix = "reg__regressor__"
    pipe = make_model("hgb", reg)

    param_dist = {
        prefix + "max_iter": [500, 800, 1200],
        prefix + "learning_rate": [0.03, 0.05, 0.08],
        prefix + "max_leaf_nodes": [31, 63, 127],
        prefix + "min_samples_leaf": [10, 20, 40],
        prefix + "l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(pipe, param_dist, n_iter=N_ITER, cv=3, scoring="r2",
                                random_state=RANDOM_STATE, n_jobs=1, verbose=0)
    search.fit(X_train, y_train)
    print(f"  최적 파라미터: {search.best_params_}")
    print(f"  튜닝 CV R² = {search.best_score_:.3f}")
    return search.best_estimator_, search.best_params_, search.best_score_


# ---------------------------------------------------------------------
# 5. 실행
# ---------------------------------------------------------------------
def main():
    df = load_data()
    X, y = df[INPUT_COLUMNS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"[분할] 학습 {len(X_train):,} / 테스트 {len(X_test):,}")

    print("\n[1단계] 알고리즘 비교 (3-fold CV)")
    result = compare_models(X_train, y_train)
    use_log = "log" in result.sort_values("cv_r2_mean").iloc[-1]["model"]

    print("\n[2단계] 하이퍼파라미터 튜닝")
    best, best_params, tuned_cv = tune(X_train, y_train, use_log)

    print("\n[3단계] 최종 평가 (한 번도 안 쓴 테스트 데이터)")
    pred = np.clip(best.predict(X_test), 0, 100)
    r2, mae = r2_score(y_test, pred), mean_absolute_error(y_test, pred)
    print(f"  테스트 R² = {r2:.3f}   MAE = {mae:.2f} g   → 목표 0.80 {'달성' if r2 >= 0.8 else '미달'}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_DIR / "sugar_model.joblib")
    report = {
        "n_rows": len(df), "n_train": len(X_train), "n_test": len(X_test),
        "comparison": result.round(4).to_dict(orient="records"),
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
        "tuned_cv_r2": round(float(tuned_cv), 4),
        "test_r2": round(float(r2), 4), "test_mae": round(float(mae), 3),
    }
    (MODEL_DIR / "model_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # 윈도우 기본값(cp949) 방지
    meta = {  # 앱의 선택 메뉴에 쓸 '대분류 → 대표식품' 목록
        "hierarchy": {g: sorted(sub["대표식품명"].unique().tolist())
                      for g, sub in df.groupby("식품대분류명")},
    }
    (MODEL_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[저장] {MODEL_DIR}/sugar_model.joblib, model_report.json, meta.json")


if __name__ == "__main__":
    main()
