# 가공식품 당류 체크 서비스 (CLI)

가공식품의 영양성분으로 **당류(g)를 예측**하고, WHO 권고 기준과 비교하며,
당류가 낮은 대안 제품과 어울리는 레시피를 추천하는 터미널 프로그램.

## 구성
| 파일 | 역할 |
|---|---|
| `model.py` | 데이터 정제 → 알고리즘 비교 → 튜닝 → `models/sugar_model.joblib` 저장 |
| `features.py` | model.py 와 app.py 가 같이 쓰는 전처리 함수 |
| `app.py` | 저장된 모델을 불러와 쓰는 CLI 프로그램 (작성 예정) |
| `data/processed_food.csv` | 식약처 전국통합식품영양성분정보(가공식품) 표준데이터 (공공데이터포털) |

## 실행
```bash
pip install -r requirements.txt
python model.py     # 모델 생성 (몇 분 소요)
python app.py       # 앱 실행 (작성 예정)
```

## 세부 기능
1. 당류 예측
2. WHO 하루 당류 기준 대비 계산
3. 당류 낮은 대안 제품 + 어울리는 레시피 추천

## 데이터 출처
- 식품의약품안전처, 전국통합식품영양성분정보(가공식품)표준데이터, 공공데이터포털(data.go.kr)
