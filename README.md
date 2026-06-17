# 웨이퍼 맵 불량 패턴 분류 (WM-811K)

반도체 웨이퍼 맵의 불량 패턴 8종을 **딥러닝(CNN)으로 자동 분류**하고,
**Grad-CAM으로 판단 근거를 시각화**한 뒤, 각 패턴을 **실제 공정·설비 원인과 연결**해
해석한 프로젝트입니다. (재료/화공 전공자의 반도체 공정·설비·품질 직무 지원 포트폴리오)

> 실제 반도체 팹 데이터(81만 장)를 다루며, 데이터에서 문제를 발견하고(클래스 불균형),
> 공정하게 평가하고(macro-F1·혼동행렬), 결과의 근거까지 검증(Grad-CAM)하는
> **"믿을 수 있는 데이터 분석"** 의 전 과정을 담았습니다.

## 주요 결과

| 항목 | 결과 |
|------|------|
| 데이터 | WM-811K, 웨이퍼 맵 **811,457장** (라벨된 불량 25,519장 사용) |
| 분류 대상 | 불량 8종: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch |
| 테스트 정확도 | **82.9%** |
| macro-F1 | **0.772** (클래스 불균형을 고려한 공정한 지표) |
| 핵심 처리 | 클래스 가중치 + 데이터 증강으로 **희소 불량 검출 개선** |
| 근거 검증 | Grad-CAM으로 모델이 **실제 불량 위치를 보고 판단**함을 확인 |

### 1) 불량 패턴 예시
![patterns](reports/figures/01_sample_per_class.png)

### 2) 혼동행렬 (어떤 불량끼리 헷갈리나)
![confusion](reports/figures/04_confusion_matrix.png)

Edge-Ring·Edge-Loc·Random은 잘 구분하는 반면, **Center↔Loc, Loc↔Edge-Loc, Scratch↔Loc**
처럼 **형태가 비슷한 국소성(localized) 불량끼리** 혼동이 발생 — 물리적으로 납득되는 오류.

### 3) Grad-CAM — 모델이 본 위치
![gradcam](reports/figures/06_gradcam.png)

가장자리 불량(Edge-Ring/Loc)은 가장자리를, 긁힘(Scratch)은 긁힌 부위를, 산발(Random)은
흩어진 지점들을 주목 → **우연이 아니라 불량 위치를 실제로 보고 분류**함을 확인.

## 불량 패턴 ↔ 공정/설비 원인 해석
패턴별 원인을 **공정 엔지니어 / CS·설비 엔지니어 두 관점**으로 정리:
👉 [`reports/defect_interpretation.md`](reports/defect_interpretation.md)

예) **Edge-Ring** → 공정: 가장자리 식각·증착 edge effect / 설비: **포커스링 마모**, 가장자리 온도제어.
Grad-CAM이 가장자리를 주목 → 설비 점검·예측정비(PdM) 신호로 연결 가능.

## 폴더 구조
```
data/raw/        원본 데이터 (LSWMD.pkl, GitHub 미포함)
data/processed/  전처리 데이터 (캐시·npz, 미포함)
src/             코드 모듈 (inspect/eda/preprocess/model/train/gradcam)
models/          학습된 모델 (미포함)
reports/         결과 (figures/, metrics.txt, defect_interpretation.md)
```

## 기술 스택
Python 3.12 · PyTorch (CUDA, RTX 3060) · scikit-learn · OpenCV · pandas · matplotlib · pytorch-grad-cam

## 재현 방법
```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# WM-811K(LSWMD.pkl)을 data/raw/ 에 넣은 뒤:
python src/eda_visualize.py   # EDA + 라벨 데이터 캐싱
python src/preprocess.py      # 64x64 통일 + train/val/test 분리
python src/train.py           # CNN 학습 + 평가(정확도/F1/혼동행렬)
python src/gradcam.py         # Grad-CAM 시각화
```
> 데이터셋: [Kaggle - WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

## 한계 및 향후 과제 (솔직한 기록)
- **클래스 불균형(최대 65배)** 으로 소수 불량(Donut·Near-full)의 표본이 적어 성능 변동이 큼.
- 형태가 유사한 **국소성 불량(Center/Loc/Scratch)** 의 혼동 → 추가 특징·해상도 개선 여지.
- 실제 root cause 확정은 데이터만으로 불가 → **commonality 분석(장비·로트·시간대)** 필요.

## 진행 상황
- [x] 0. 개발 환경 설정
- [x] 1. 데이터 확보
- [x] 2. EDA + 시각화
- [x] 3. 전처리
- [x] 4. CNN 분류 모델 (test acc 82.9%, macro-F1 0.772)
- [x] 5. Grad-CAM 시각화
- [x] 6. 공정/설비 해석 + 문서 정리
