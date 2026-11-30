"""심사 의견 대응용 — 단일 모델과 제안 앙상블의 학습·예측 계산 비용을 잰다(정확도 결과는 바꾸지 않음).

재는 것(대상마다, 전체 샘플로 한 번 학습하는 실제 사용 상황):
  single_search   XGB 하나: 내부 4겹 격자 탐색(설정 4개) + 전체 재학습
  ensemble_search 제안 모델: 세 기반 모델의 격자 탐색·재학습 + 4겹 교차검증 예측 + 플랫폼별 가중치 학습
  predict         구성 1개(샘플 1행)와 전체 샘플의 예측 시간: XGB 하나 대 세 모델 + 가중 결합
  measured_sum    참고: 한 플랫폼에서 158개 구성을 한 번씩 실측한 시간의 합(실측값에서 계산)

스레드는 원 실험과 같이 모델당 1개(OMP_NUM_THREADS=1, n_jobs=1). 반복해 중앙값을 기록한다.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/measure_overhead.py [--repeats 5]
산출: paper/smj/results/smj_overhead.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_smj_experiments import (BASE_NAMES, LEARNERS, OUT_DIR, PlatformWeights, fit_base,  # noqa: E402
                                 load_data)

TARGETS = ["avg_train", "avg_infer", "peak_mem"]


def timed(fn, repeats):
    """fn을 repeats번 실행해 걸린 시간(초) 목록과 마지막 반환값을 돌려준다."""
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return ts, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    data = load_data()
    out = {"_meta": {"machine": platform.machine(), "processor": platform.processor(), "python": platform.python_version(),
                     "threads_per_model": 1, "repeats": args.repeats,
                     "note": "전체 샘플로 한 번 학습할 때의 시간. 중첩 교차검증 평가 시간이 아님."}}
    for tgt in TARGETS:
        d = data[tgt]
        X, y, groups, plat, C = d["X"], d["y"], d["groups"], d["plat"], d["C"]
        z = np.log(y)
        cv = GroupKFold(4, shuffle=True, random_state=0)

        # --- 학습: XGB 하나(격자 탐색 포함)
        def single():
            mk, grid = LEARNERS["xgb"]
            return GridSearchCV(mk(), grid, cv=cv, scoring="r2", n_jobs=1).fit(X, z, groups=groups)
        t_single, gs = timed(single, args.repeats)

        # --- 학습: 제안 모델(세 기반 모델 탐색 + 교차검증 예측 + 플랫폼별 가중치)
        def ensemble():
            models, O, params = fit_base(X, z, groups, cv)
            comb = PlatformWeights().fit(O, z, C, plat, groups, 0)
            return models, comb, params
        t_ens, (models, comb, params) = timed(ensemble, args.repeats)

        # --- 학습(탐색 없이 선택된 설정으로 한 번씩만): 참고값
        def refit_single():
            return clone(gs.best_estimator_).fit(X, z)

        def refit_three():
            return [clone(m).fit(X, z) for m in models]
        t_refit1, _ = timed(refit_single, args.repeats)
        t_refit3, _ = timed(refit_three, args.repeats)

        # --- 가중치 학습만(교차검증 예측이 이미 있을 때)
        _, O, _ = fit_base(X, z, groups, cv)
        t_w, _ = timed(lambda: PlatformWeights().fit(O, z, C, plat, groups, 0), max(args.repeats, 20))

        # --- 예측: 1행과 전체
        xgb = gs.best_estimator_
        row = X[:1]

        def pred_single_row():
            return np.exp(xgb.predict(row))

        def pred_ens_row():
            P = np.column_stack([m.predict(row) for m in models])
            return np.exp(comb.predict(P, C[:1], plat[:1]))

        def pred_single_all():
            return np.exp(xgb.predict(X))

        def pred_ens_all():
            P = np.column_stack([m.predict(X) for m in models])
            return np.exp(comb.predict(P, C, plat))
        for f in (pred_single_row, pred_ens_row):   # 첫 호출 비용 제외
            f()
        tp1, _ = timed(pred_single_row, 200)
        tp3, _ = timed(pred_ens_row, 200)
        tpa1, _ = timed(pred_single_all, 20)
        tpa3, _ = timed(pred_ens_all, 20)
        per_base = {}
        for b, m in zip(BASE_NAMES, models):
            m.predict(row)
            per_base[b] = float(np.median(timed(lambda m=m: m.predict(row), 200)[0]) * 1000)

        med = lambda a: float(np.median(a))
        o = {"n": int(len(y)), "n_features": int(X.shape[1]), "best_params": params,
             "train_single_search_s": med(t_single), "train_ensemble_search_s": med(t_ens),
             "train_ratio_search": med(t_ens) / med(t_single),
             "train_single_refit_s": med(t_refit1), "train_three_refit_s": med(t_refit3),
             "train_ratio_refit": med(t_refit3) / med(t_refit1),
             "weights_fit_ms": med(t_w) * 1000,
             "predict_single_row_ms": med(tp1) * 1000, "predict_ensemble_row_ms": med(tp3) * 1000,
             "predict_per_base_row_ms": per_base,
             "predict_single_all_ms": med(tpa1) * 1000, "predict_ensemble_all_ms": med(tpa3) * 1000,
             "raw": {"train_single_search_s": t_single, "train_ensemble_search_s": t_ens}}
        if tgt in ("avg_train", "avg_infer"):
            # 한 플랫폼에서 158개 구성을 한 번씩 실행한 실측 시간의 합(초)
            o["measured_sum_s_by_platform"] = {str(p): float(y[plat == p].sum()) for p in sorted(set(plat))}
            o["measured_min_max_s"] = [float(y.min()), float(y.max())]
        out[tgt] = o
        print(f"\n=== {tgt} (n={o['n']}) ===")
        print(f"  학습(탐색 포함)  XGB 하나 {o['train_single_search_s']:.1f} s | 제안 {o['train_ensemble_search_s']:.1f} s | {o['train_ratio_search']:.1f}배")
        print(f"  학습(설정 고정)  XGB 하나 {o['train_single_refit_s']:.2f} s | 세 모델 {o['train_three_refit_s']:.2f} s | {o['train_ratio_refit']:.1f}배 | 가중치 학습 {o['weights_fit_ms']:.1f} ms")
        print(f"  예측(구성 1개)   XGB 하나 {o['predict_single_row_ms']:.2f} ms | 제안 {o['predict_ensemble_row_ms']:.2f} ms | 기반 모델별 {per_base}")
        print(f"  예측(전체 {o['n']}개) XGB 하나 {o['predict_single_all_ms']:.1f} ms | 제안 {o['predict_ensemble_all_ms']:.1f} ms")
        if "measured_sum_s_by_platform" in o:
            print("  실측 시간 합(초, 플랫폼별, 1회):", {k: round(v, 1) for k, v in o["measured_sum_s_by_platform"].items()},
                  "| 범위", [round(v, 4) for v in o["measured_min_max_s"]])
        print("  선택된 설정:", params, flush=True)
    path = os.path.join(OUT_DIR, "smj_overhead.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
