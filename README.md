# 딥러닝 기말 개인 프로젝트 — 기울기 누적(Gradient Accumulation)

**질문:** 숫자 이미지 8장씩으로 32장 배치 학습을 재현할 수 있을까?

| 실험 | 한 번에 읽는 사진 | 가중치 갱신 시점 |
|---|---|---|
| A · 기준 | 32장 | 32장의 평균 손실로 한 번 갱신 |
| B · 작은 배치 | 8장 | 8장의 평균 손실로 매번 갱신 |
| C · 기울기 누적 | 8장 | 8장씩 4번 기울기를 모은 뒤 한 번 갱신 (각 묶음 손실 ÷ 4) |

## 필요한 패키지

- Python 3.9 이상 (실험 환경: Python 3.11.14)
- `torch` (실험 환경: 2.6.0, CPU로 실행 가능)
- `scikit-learn` (실험 환경: 1.8.0)
- `numpy` (실험 환경: 1.26.4)

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
# 1) A·B·C 기본 실험 (5 에포크) → 결과표 출력
python grad_accum.py

# 2) 처음 32장만 실행 → C의 갱신 횟수와 A 대비 최대 가중치 차이 출력
python grad_accum.py --first32
```

### 4장 실험 (발표 영상)

장비가 한 번에 4장만 처리하는 조건은 `grad_accum.py`의 `CONFIGS`에서 C 줄을 바꾼 뒤 처음 32장만 실행합니다.

```python
# 변경 전 (8장 x 4묶음)
"C": dict(micro_batch=8, accum_steps=4),
# 변경 후 (4장 x 8묶음, 각 묶음 손실 / 8)
"C": dict(micro_batch=4, accum_steps=8),
```

```bash
python grad_accum.py --first32
```

C 줄을 4장 × 8묶음으로 바꾼 코드는 `grad_accum_4images.py`로 함께 올려 두었습니다.

```bash
python grad_accum_4images.py --first32
```

| C 설정 | 처음 32장 후 갱신 횟수 | A 대비 최대 가중치 차이 |
|---|---|---|
| 8장 × 4묶음 | 1 | 7.451e-09 |
| 4장 × 8묶음 | 1 | 7.451e-09 |

## 공통 설정

- 데이터: `sklearn.datasets.load_digits()`, 픽셀 ÷ 16, 64차원 벡터
- 분할: `train_test_split(train_size=1280, stratify=y, random_state=42)` → 학습 1280장 / 테스트 517장
- 학습 샘플 순서 고정 (셔플 없음) → A의 첫 32장 = B·C의 첫 4묶음
- 모델: `Linear(64, 32) → ReLU → Linear(32, 10)`
- 손실/최적화: 평균 `CrossEntropyLoss`, `SGD(lr=0.1, momentum=0)`, 5 에포크
- `torch.manual_seed(0)`로 모델 하나를 만들어 초기 가중치를 저장하고, 모든 실험이 그 상태에서 시작

## 핵심 코드 (`train()` 함수)

```python
loss = criterion(model(xb), yb)      # 묶음의 평균 손실
loss = loss / accum_steps            # 32장 평균과 같은 비중으로 조정
loss.backward()                      # 기울기가 .grad에 더해짐(누적)
if (i + 1) % accum_steps == 0:       # accum_steps 묶음을 모았으면
    optimizer.step()                 # 한 번 갱신
    optimizer.zero_grad()            # 기울기 초기화
```

A = `(micro_batch=32, accum_steps=1)`, B = `(8, 1)`, C = `(8, 4)` (`CONFIGS`에 정의).

## 결과 (`results/` 폴더에 출력 저장)

| 방법 | 첫 32장 후 A와의 최대 차이 | 총 갱신 횟수 | 정답 수 / 517 | 정확도 |
|---|---|---|---|---|
| A | 0 (자기 자신과 비교) | 200 | 464 / 517 | 89.75% |
| B | 1.022e-02 | 800 | 495 / 517 | 95.74% |
| C | 7.451e-09 | 200 | 464 / 517 | 89.75% |
