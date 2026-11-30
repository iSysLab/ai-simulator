"""제안 모델(ExtraTrees·GPR·MLP 세 개, 플랫폼별 가중·절대 오차 기준)의 학습·예측 계산 비용을 잰다.

전체 샘플로 한 번 학습하는 경우이며(중첩 교차검증 평가 시간이 아님) 모델당 스레드는 1개다.
  XGB 하나      : 격자 탐색 + 재학습
  제안 모델      : 다섯 학습기(ExtraTrees, GPR, MLP 세 개)의 격자 탐색 + 재학습 + 4겹 교차검증 예측 + 가중치 계산
다른 작업이 돌지 않을 때 실행한다.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/measure_cost_final.py [--repeats 3]
산출: paper/smj/results/smj_cost_final.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_smj_final import simplex_lad  # noqa: E402
from run_smj_final import LEARNERS, fit_base  # noqa: E402
from run_smj_experiments import OUT_DIR, load_data  # noqa: E402

PARTS = ["et", "gpr", "mlp_a", "mlp_b", "mlp_c"]
COLS = {"et": [0], "gpr": [1], "mlp": [2, 3, 4]}


def med_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    data = load_data()
    out = {"_meta": {"machine": platform.machine(), "threads_per_model": 1, "repeats": args.repeats,
                     "note": "전체 샘플로 한 번 학습할 때의 시간. 중첩 교차검증 평가 시간이 아님."}}
    for tgt in ("avg_train", "avg_infer", "peak_mem"):
        d = data[tgt]
        X, y, groups, plat = d["X"], d["y"], d["groups"], d["plat"]
        z = np.log(y)
        cv = GroupKFold(4, shuffle=True, random_state=0)
        t_xgb, t_ens, per = [], [], {}
        for _ in range(args.repeats):
            mk, grid = LEARNERS["xgb"]
            t0 = time.perf_counter()
            xgb = GridSearchCV(mk(), grid, cv=cv, scoring="r2", n_jobs=1).fit(X, z, groups=groups).best_estimator_
            t_xgb.append(time.perf_counter() - t0)
            timing = {}
            t0 = time.perf_counter()
            models, O = fit_base(X, z, groups, cv, timing=timing, names=PARTS)
            Om = np.column_stack([O[:, c].mean(axis=1) for c in COLS.values()])
            W = {p: simplex_lad(Om[plat == p], z[plat == p]) for p in np.unique(plat)}
            t_ens.append(time.perf_counter() - t0)
            for k, v in timing.items():
                per.setdefault(k, []).append(v)

        def predict(rows, platforms):
            P = np.column_stack([m.predict(rows) for m in models])
            Pm = np.column_stack([P[:, c].mean(axis=1) for c in COLS.values()])
            return np.exp(np.sum(Pm * np.array([W[p] for p in platforms]), axis=1))

        row = X[:1]
        predict(row, plat[:1]); xgb.predict(row)                       # 첫 호출의 준비 시간 제외
        o = {"n": int(len(y)), "train_xgb_s": float(np.median(t_xgb)), "train_proposed_s": float(np.median(t_ens)),
             "train_ratio": float(np.median(t_ens) / np.median(t_xgb)),
             "train_per_learner_s": {k: float(np.median(v)) for k, v in per.items()},
             "weights_ms": med_ms(lambda: {p: simplex_lad(Om[plat == p], z[plat == p]) for p in np.unique(plat)}, 20),
             "predict_row_xgb_ms": med_ms(lambda: xgb.predict(row), 200),
             "predict_row_proposed_ms": med_ms(lambda: predict(row, plat[:1]), 200),
             "predict_row_per_learner_ms": {b: med_ms(lambda m=m: m.predict(row), 100) for b, m in zip(PARTS, models)},
             "predict_all_xgb_ms": med_ms(lambda: xgb.predict(X), 20),
             "predict_all_proposed_ms": med_ms(lambda: predict(X, plat), 20),
             "weights": {p: [float(v) for v in w] for p, w in W.items()}}
        out[tgt] = o
        print(f"{tgt}: 학습 XGB {o['train_xgb_s']:.1f} s | 제안 {o['train_proposed_s']:.1f} s ({o['train_ratio']:.0f}배) {{" +
              ", ".join(f"{k} {v:.1f}" for k, v in o["train_per_learner_s"].items()) + f"}} | 가중치 {o['weights_ms']:.0f} ms"
              f" | 구성 1개 예측 XGB {o['predict_row_xgb_ms']:.2f} ms, 제안 {o['predict_row_proposed_ms']:.2f} ms {{" +
              ", ".join(f"{k} {v:.2f}" for k, v in o["predict_row_per_learner_ms"].items()) + "}"
              f" | 전체 {o['n']}개 예측 XGB {o['predict_all_xgb_ms']:.1f} ms, 제안 {o['predict_all_proposed_ms']:.1f} ms", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, "smj_cost_final.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
