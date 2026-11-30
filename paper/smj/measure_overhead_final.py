"""제안 구성(XGB·ExtraTrees·GPR·MLP, 플랫폼별 가중·절대 오차 기준)의 학습·예측 계산 비용을 잰다.

비교: XGB 하나(격자 탐색 포함) 대 제안 구성 전체(네 모델의 격자 탐색·재학습 + 4겹 교차검증 예측 + 가중치 학습).
스레드는 모델당 1개. 사용: .venv/bin/python -B paper/smj/measure_overhead_final.py [--repeats 3]
산출: paper/smj/results/smj_overhead_final.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_pool_l1 import simplex_lad  # noqa: E402
from run_diverse_pool import augment, fit_pool  # noqa: E402
from run_smj_experiments import OUT_DIR, load_data  # noqa: E402

FINAL4 = ["xgb", "et", "gpr", "mlp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    data = load_data()
    out = {"_meta": {"machine": platform.machine(), "threads_per_model": 1, "repeats": args.repeats}}
    for tgt in ("avg_train", "avg_infer", "peak_mem"):
        d = data[tgt]
        X, y, groups, plat = augment(d), d["y"], d["groups"], d["plat"]
        z = np.log(y)
        cv = GroupKFold(4, shuffle=True, random_state=0)
        t_single, t_ens, per_model = [], [], {}
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            fit_pool(X, z, groups, cv, names=["xgb"])
            t_single.append(time.perf_counter() - t0)
            timing = {}
            t0 = time.perf_counter()
            models, O = fit_pool(X, z, groups, cv, names=FINAL4, timing=timing)
            W = {p: simplex_lad(O[plat == p], z[plat == p]) for p in np.unique(plat)}
            t_ens.append(time.perf_counter() - t0)
            for k, v in timing.items():
                per_model.setdefault(k, []).append(v)
        t0 = time.perf_counter()
        for _ in range(20):
            W = {p: simplex_lad(O[plat == p], z[plat == p]) for p in np.unique(plat)}
        t_w = (time.perf_counter() - t0) / 20
        row = X[:1]
        for m in models:
            m.predict(row)

        def pred_row():
            P = np.column_stack([m.predict(row) for m in models])
            return float(np.exp(P @ W[plat[0]])[0])
        ts = []
        for _ in range(200):
            t0 = time.perf_counter(); pred_row(); ts.append(time.perf_counter() - t0)
        t1 = []
        for _ in range(200):
            t0 = time.perf_counter(); models[0].predict(row); t1.append(time.perf_counter() - t0)
        pm = {}
        for b, m in zip(FINAL4, models):
            tt = []
            for _ in range(100):
                t0 = time.perf_counter(); m.predict(row); tt.append(time.perf_counter() - t0)
            pm[b] = float(np.median(tt) * 1000)
        out[tgt] = {"n": int(len(y)), "train_single_s": float(np.median(t_single)), "train_ensemble_s": float(np.median(t_ens)),
                    "train_ratio": float(np.median(t_ens) / np.median(t_single)),
                    "train_per_model_s": {k: float(np.median(v)) for k, v in per_model.items()}, "weights_ms": t_w * 1000,
                    "predict_single_row_ms": float(np.median(t1) * 1000), "predict_ensemble_row_ms": float(np.median(ts) * 1000),
                    "predict_per_model_row_ms": pm}
        o = out[tgt]
        print(f"{tgt}: 학습 XGB 하나 {o['train_single_s']:.1f} s | 제안 {o['train_ensemble_s']:.1f} s ({o['train_ratio']:.0f}배) | 모델별 {{" +
              ", ".join(f"{k} {v:.1f}" for k, v in o["train_per_model_s"].items()) + f"}} | 가중치 {o['weights_ms']:.0f} ms"
              f" | 예측 1개 XGB {o['predict_single_row_ms']:.2f} ms, 제안 {o['predict_ensemble_row_ms']:.2f} ms {{" +
              ", ".join(f"{k} {v:.2f}" for k, v in pm.items()) + "}", flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, "smj_overhead_final.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
