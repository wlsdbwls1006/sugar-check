# 가공식품 당류 체크 서비스 (CLI)

가공식품의 영양성분으로 **당류(g)를 예측**하고, WHO 권고 기준과 비교하며,
당류가 낮은 대안 제품과 비슷한 맛의 저당 레시피를 추천하는 터미널 프로그램입니다.

## 세부 기능
1. **당류 예측**: 제품 이름·식품 종류·영양성분을 입력하면 저장된 모델로 100g(ml)당 당류를 예측
2. **WHO 기준 대비 계산**: 먹는 양과 하루 열량을 입력하면 WHO 하루 권고(총 에너지의 10% 미만, 가능하면 5% 미만) 대비 몇 %인지 계산
3. **대안 제품 + 레시피**: 당류가 40% 이상 낮은 비슷한 제품과, 제품의 맛 느낌(상큼·달콤·고소·크리미·매콤·짭짤)에 맞는 저당 레시피 추천

## 구성
| 파일 | 역할 |
|---|---|
| `model.py` | 데이터 정제 → 알고리즘 비교 → 튜닝 → `models/sugar_model.joblib` 저장 |
| `features.py` | model.py 와 app.py 가 같이 쓰는 전처리 함수 |
| `app.py` | 저장된 모델을 불러와 쓰는 CLI 프로그램 |
| `recipes.json` | 맛 느낌별 저당 레시피 (직접 구성) |
| `data/processed_food.csv` | 식약처 전국통합식품영양성분정보(가공식품) 표준데이터 (공공데이터포털) |
| `models/` | 학습된 모델과 성능 기록 (model.py 실행 결과) |

## 실행
```bash
pip install -r requirements.txt
python model.py     # 모델 생성 (몇 분 소요, 이미 models/ 가 있으면 생략 가능)
python app.py       # 앱 실행
```

## 모델 성능
- 목표 변수: 당류(g, 100g 또는 100ml 당) / 알고리즘: HistGradientBoostingRegressor (튜닝)
- 교차검증 R² 0.810, 테스트 R² 0.807, 평균 절대 오차(MAE) 3.59 g

## 데이터·참고 출처
- 식품의약품안전처, 전국통합식품영양성분정보(가공식품)표준데이터, 공공데이터포털(data.go.kr)
- WHO, Guideline: Sugars intake for adults and children (2015)
- 레시피는 일반적인 조리법을 바탕으로 구성한 예시이며 의학적 조언이 아닙니다.
- 개발에는 AI 코딩 도구(GitHub Copilot, Claude)를 활용했습니다.
