"""
딥러닝 기말 개인 프로젝트 - 기울기 누적(Gradient Accumulation)

질문: 숫자 이미지 8장씩으로 32장 배치 학습을 재현할 수 있을까?

  A (기준)      : 32장을 읽고, 32장의 평균 손실로 한 번 갱신
  B (작은 배치)  :  8장을 읽고,  8장의 평균 손실로 매번 갱신
  C (기울기 누적):  8장씩 네 번 기울기를 모은 뒤 한 번 갱신
                   (각 묶음의 평균 손실을 4로 나누어 32장 평균과 같은 비중으로 반영)

사용법
  python grad_accum.py                    # A·B·C 기본 실험 (5 에포크) + 결과표
  python grad_accum.py --micro 4          # 영상용: 4장씩 처리, 처음 32장만 실행해 A와 비교
  python grad_accum.py --micro 4 --no-scale   # (오류 재현용) 손실을 나누지 않으면 어떻게 되는가
"""
import argparse
import copy

import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 공통 설정
# ----------------------------------------------------------------------
SEED = 0
LR = 0.1
EPOCHS = 5
TARGET_BATCH = 32  # A가 한 번 갱신할 때 사용하는 이미지 수


def load_data():
    """load_digits -> /16 정규화 -> 64차원 벡터, 1280장 학습 / 517장 테스트."""
    digits = load_digits()
    X = digits.data / 16.0  # (1797, 64), 이미 8x8 이미지를 펼친 형태
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=1280, stratify=y, random_state=42
    )
    to_x = lambda a: torch.tensor(a, dtype=torch.float32)
    to_y = lambda a: torch.tensor(a, dtype=torch.long)
    return to_x(X_tr), to_y(y_tr), to_x(X_te), to_y(y_te)


def make_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


# ----------------------------------------------------------------------
# 학습 루프: micro_batch 장씩 읽고, accum_steps 번 기울기를 모은 뒤 한 번 갱신
#   A = (32, 1)   B = (8, 1)   C = (8, 4)   영상 = (4, 8)
# ----------------------------------------------------------------------
def train(init_state, X, y, micro_batch, accum_steps, epochs=EPOCHS,
          max_samples=None, scale_loss=True):
    model = make_model()
    model.load_state_dict(copy.deepcopy(init_state))  # 같은 초기 가중치에서 시작
    criterion = nn.CrossEntropyLoss()  # 평균(mean) 교차 엔트로피
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)

    n = len(X)
    step_count = 0      # optimizer.step() 실행 횟수
    seen = 0            # 지금까지 처리한 학습 이미지 수
    W_first32 = None    # 첫 32장을 처리한 직후의 첫 번째 선형 층 가중치

    model.train()
    optimizer.zero_grad()
    for epoch in range(epochs):
        # 학습 샘플 순서 고정: 셔플하지 않고 분할 직후 순서 그대로 사용
        for i, start in enumerate(range(0, n, micro_batch)):
            xb = X[start:start + micro_batch]
            yb = y[start:start + micro_batch]

            logits = model(xb)                 # 10개 점수(logit)를 그대로
            loss = criterion(logits, yb)       # 교차 엔트로피에 입력 (묶음 평균 손실)

            if scale_loss:
                loss = loss / accum_steps      # 32장 평균과 같은 비중으로 조정
            loss.backward()                    # 기울기가 .grad 에 "더해짐"(누적)

            if (i + 1) % accum_steps == 0:     # accum_steps 묶음을 모았으면
                optimizer.step()               # 모은 기울기로 가중치를 한 번 갱신
                optimizer.zero_grad()          # 다음 누적을 위해 기울기 초기화
                step_count += 1

            seen += len(xb)
            if seen == TARGET_BATCH and W_first32 is None:
                W_first32 = model[0].weight.detach().clone()

            if max_samples is not None and seen >= max_samples:
                return model, step_count, W_first32
    return model, step_count, W_first32


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    pred = model(X).argmax(dim=1)
    correct = (pred == y).sum().item()
    return correct, correct / len(y)


# ----------------------------------------------------------------------
def run_main(X_tr, y_tr, X_te, y_te, init_state):
    configs = {
        "A": dict(micro_batch=32, accum_steps=1),
        "B": dict(micro_batch=8, accum_steps=1),
        "C": dict(micro_batch=8, accum_steps=4),
    }
    print("실행 전 예상: C(기울기 누적)가 A와 가장 비슷할 것이다.\n")
    results = {}
    for name, cfg in configs.items():
        model, steps, W32 = train(init_state, X_tr, y_tr, **cfg)
        correct, acc = evaluate(model, X_te, y_te)
        results[name] = dict(steps=steps, W32=W32, correct=correct, acc=acc)

    W_A = results["A"]["W32"]
    print(f"{'방법':<4}{'첫 32장 후 A와의 최대 차이':>26}{'총 갱신 횟수':>12}"
          f"{'정답 수 / 517':>16}{'정확도':>10}")
    print("-" * 74)
    for name, r in results.items():
        diff = (W_A - r["W32"]).abs().max().item()
        r["diff"] = diff
        diff_s = "0 (자기 자신)" if name == "A" else f"{diff:.3e}"
        print(f"{name:<6}{diff_s:>26}{r['steps']:>14}"
              f"{r['correct']:>12} / {len(y_te)}{r['acc']*100:>10.2f}%")

    # 참고: 첫 32장 후 초기 가중치에서 얼마나 움직였는지 (차이의 상대적 크기 판단용)
    W0 = init_state["0.weight"]
    print(f"\n[참고] 첫 32장 후 A의 가중치 변화량 max|W_A - W_init| = "
          f"{(W_A - W0).abs().max().item():.3e}")
    print(f"[참고] 5 에포크 후 A와 C의 최종 첫 층 가중치 최대 차이는 "
          f"--final-diff 옵션으로 확인")
    return results


def run_video(X_tr, y_tr, init_state, micro, scale_loss):
    """영상용: 장비가 한 번에 micro장만 처리할 때, 처음 32장만 실행해 A와 비교."""
    assert TARGET_BATCH % micro == 0, "micro는 32의 약수여야 합니다."
    accum = TARGET_BATCH // micro
    print(f"[조건] 한 번에 {micro}장 -> {accum}묶음의 기울기를 모은 뒤 한 번 갱신, "
          f"각 묶음 손실 / {accum if scale_loss else 1}")

    _, steps_A, W_A = train(init_state, X_tr, y_tr, 32, 1, max_samples=32)
    _, steps_X, W_X = train(init_state, X_tr, y_tr, micro, accum,
                            max_samples=32, scale_loss=scale_loss)
    _, steps_B, W_B = train(init_state, X_tr, y_tr, micro, 1, max_samples=32)

    print(f"A  (32장 x 1, 갱신 {steps_A}회)")
    print(f"{micro}장 x {accum} 누적  : 갱신 횟수 = {steps_X}, "
          f"A 대비 최대 가중치 차이 = {(W_A - W_X).abs().max().item():.3e}")
    print(f"{micro}장 매번 갱신(비교): 갱신 횟수 = {steps_B}, "
          f"A 대비 최대 가중치 차이 = {(W_A - W_B).abs().max().item():.3e}")


def final_diff(X_tr, y_tr, init_state):
    mA, _, _ = train(init_state, X_tr, y_tr, 32, 1)
    mC, _, _ = train(init_state, X_tr, y_tr, 8, 4)
    d = (mA[0].weight - mC[0].weight).abs().max().item()
    print(f"5 에포크 후 max|W_A - W_C| = {d:.3e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--micro", type=int, default=None,
                   help="영상 실험: 한 번에 처리할 이미지 수 (예: 4). 처음 32장만 실행")
    p.add_argument("--no-scale", action="store_true",
                   help="손실을 누적 횟수로 나누지 않음 (잘못된 구현 재현용)")
    p.add_argument("--final-diff", action="store_true",
                   help="5 에포크 후 A와 C의 최종 가중치 차이 출력")
    p.add_argument("--float64", action="store_true",
                   help="배정밀도로 실행 (부동소수점 반올림 오차 확인용)")
    args = p.parse_args()

    if args.float64:
        torch.set_default_dtype(torch.float64)
    torch.manual_seed(SEED)

    X_tr, y_tr, X_te, y_te = load_data()
    if args.float64:
        X_tr, X_te = X_tr.double(), X_te.double()

    # 모델 하나를 만들고 초기 가중치를 저장 -> 모든 실험이 이 상태에서 시작
    init_state = copy.deepcopy(make_model().state_dict())

    if args.micro is not None:
        run_video(X_tr, y_tr, init_state, args.micro, not args.no_scale)
    elif args.final_diff:
        final_diff(X_tr, y_tr, init_state)
    else:
        run_main(X_tr, y_tr, X_te, y_te, init_state)


if __name__ == "__main__":
    main()
