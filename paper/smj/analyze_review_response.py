"""심사 의견 대응용 추가 분석 — 저장된 예측(preds_*.npz)과 smj_results.json만 읽는다(재학습 없음, 결정적).

계산하는 것:
  A. 제안 모델(플랫폼별 가중 결합)과 단순 평균의 비교: 전체·플랫폼별 MAPE, 시드별 우열, 구성 단위 Wilcoxon(방향 포함)
  B. 기반 모델 간 로그 오차의 상관(결합으로 줄일 수 있는 오차의 크기)
  C. 사후 최적 가중치(검증 예측에 직접 맞춘 가중치)로 얻는 MAPE — 가중치를 정확히 알았을 때의 상한
  D. 피크 메모리의 플랫폼·계열별 오차와 오차가 큰 구성의 비중
  E. 외부 폴드별 학습 가중치의 변동

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_review_response.py
산출: paper/smj/results/smj_review_analysis.json
"""
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "paper", "smj", "results")
TARGETS = ["avg_train", "avg_infer", "peak_mem"]
BASE = ["xgb", "gb", "rf"]
PLAT_KO = {"Desktop CPU": "x86 CPU", "CUDA": "CUDA GPU", "Mac CPU": "ARM CPU", "MPS": "MPS"}


def simplex_ls(O, z):
    """min ||z − O·w||², w ≥ 0, Σw = 1 (run_smj_experiments.simplex_ls와 같은 문제)."""
    k = O.shape[1]
    res = minimize(lambda w: np.sum((z - O @ w) ** 2), np.full(k, 1.0 / k),
                   jac=lambda w: -2.0 * O.T @ (z - O @ w), method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}])
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def mape(p, y):
    return float(np.mean(np.abs(p - y) / y) * 100)


def seed_mape(P, y, mask=None):
    """시드별 MAPE 배열."""
    if mask is None:
        mask = np.ones(len(y), bool)
    return np.array([mape(P[s][mask], y[mask]) for s in range(P.shape[0])])


def cfg_abs_log_err(P, y, groups):
    """구성별 |ln 예측 − ln 실측|(시드·플랫폼 평균) — 원 실험의 Wilcoxon 입력과 같은 정의."""
    e = np.abs(np.log(P) - np.log(y)).mean(axis=0)
    cfg = np.unique(groups)
    return np.array([e[groups == g].mean() for g in cfg])


def paired_cfg(P_a, P_b, y, groups):
    """구성 단위 쌍대 비교: a가 더 정확한 구성 수, 양측·단측 p값(단측: a의 오차가 더 작다)."""
    ca, cb = cfg_abs_log_err(P_a, y, groups), cfg_abs_log_err(P_b, y, groups)
    return {"a_better_cfg": int((ca < cb).sum()), "n_cfg": int(len(ca)),
            "median_diff_a_minus_b": float(np.median(ca - cb)), "mean_diff_a_minus_b": float(np.mean(ca - cb)),
            "p_two_sided": float(wilcoxon(ca, cb).pvalue),
            "p_a_better": float(wilcoxon(ca, cb, alternative="less").pvalue),
            "p_b_better": float(wilcoxon(ca, cb, alternative="greater").pvalue)}


def main():
    res = json.load(open(os.path.join(RES, "smj_results.json")))
    out = {}
    for tgt in TARGETS:
        z = np.load(os.path.join(RES, f"preds_{tgt}.npz"), allow_pickle=True)
        y, plat, fam, groups = z["y"], z["plat"], z["fam"], z["groups"]
        P = {m: z[m] for m in z.files if m not in ("y", "plat", "fam", "groups")}
        n_seed = P["xgb"].shape[0]
        plats = [p for p in PLAT_KO if p in set(plat)]
        o = {"n": int(len(y)), "n_seeds": int(n_seed)}

        # ---- A. 전체·플랫폼별 MAPE와 제안 대 단순 평균
        methods = BASE + ["average", "global_w", "platform_w", "tree_gate", "meta_stack"]
        o["mape_overall"] = {m: {"mean": float(seed_mape(P[m], y).mean()), "sd": float(seed_mape(P[m], y).std(ddof=1))}
                             for m in methods}
        o["mdape_overall"] = {m: float(np.mean([np.median(np.abs(P[m][s] - y) / y) * 100 for s in range(n_seed)]))
                              for m in methods}
        o["mape_by_platform"] = {PLAT_KO[p]: {m: float(seed_mape(P[m], y, plat == p).mean()) for m in methods}
                                 for p in plats}
        cond = {}
        for p in plats:
            row = o["mape_by_platform"][PLAT_KO[p]]
            best = min(BASE, key=lambda b: row[b])
            cond[PLAT_KO[p]] = {"best_single": best, "best_single_mape": row[best],
                                "average_minus_best": row["average"] - row[best],
                                "proposed_minus_best": row["platform_w"] - row[best],
                                "proposed_minus_average": row["platform_w"] - row["average"]}
        o["conditions"] = cond
        d = seed_mape(P["platform_w"], y) - seed_mape(P["average"], y)
        o["proposed_vs_average"] = {"delta_mape_mean": float(d.mean()), "delta_mape_sd": float(d.std(ddof=1)),
                                    "proposed_lower_seeds": int((d < 0).sum()),
                                    "cfg": paired_cfg(P["platform_w"], P["average"], y, groups)}
        best_single = res[tgt]["best_single"]
        o["best_single"] = best_single
        for m in ("average", "platform_w", "global_w"):
            dd = seed_mape(P[m], y) - seed_mape(P[best_single], y)
            o[f"{m}_vs_best_single"] = {"delta_mape_mean": float(dd.mean()), "lower_seeds": int((dd < 0).sum()),
                                        "cfg": paired_cfg(P[m], P[best_single], y, groups)}

        # ---- B. 기반 모델 간 로그 오차 상관
        def corr_block(mask):
            cs, ratio, rmse = [], [], []
            for s in range(n_seed):
                R = np.column_stack([np.log(P[b][s][mask]) - np.log(y[mask]) for b in BASE])
                cs.append(np.corrcoef(R.T))
                # 세 오차를 같은 비중으로 평균했을 때의 평균제곱오차 / 단일 모델 평균제곱오차의 평균
                ratio.append(np.mean(R.mean(axis=1) ** 2) / np.mean(R ** 2))
                rmse.append(np.sqrt(np.mean(R ** 2, axis=0)))
            c = np.mean(cs, axis=0)
            return {"xgb_gb": float(c[0, 1]), "xgb_rf": float(c[0, 2]), "gb_rf": float(c[1, 2]),
                    "mean_pairwise": float((c[0, 1] + c[0, 2] + c[1, 2]) / 3),
                    "avg_mse_ratio": float(np.mean(ratio)),
                    "log_rmse": dict(zip(BASE, np.mean(rmse, axis=0).round(4).tolist()))}
        o["error_corr"] = {"all": corr_block(np.ones(len(y), bool))}
        for p in plats:
            o["error_corr"][PLAT_KO[p]] = corr_block(plat == p)

        # ---- C. 사후 최적 가중치(검증 예측에 직접 맞춤)
        orc_plat, orc_glob, orc_w = [], [], {PLAT_KO[p]: [] for p in plats}
        orc_plat_by = {PLAT_KO[p]: [] for p in plats}
        for s in range(n_seed):
            L = np.column_stack([np.log(P[b][s]) for b in BASE])
            zz = np.log(y)
            pred_p = np.zeros(len(y))
            for p in plats:
                m = plat == p
                w = simplex_ls(L[m], zz[m])
                orc_w[PLAT_KO[p]].append(w)
                pred_p[m] = L[m] @ w
                orc_plat_by[PLAT_KO[p]].append(mape(np.exp(pred_p[m]), y[m]))
            orc_plat.append(mape(np.exp(pred_p), y))
            orc_glob.append(mape(np.exp(L @ simplex_ls(L, zz)), y))
        o["oracle"] = {"platform_w_mape": float(np.mean(orc_plat)), "global_w_mape": float(np.mean(orc_glob)),
                       "platform_w_mape_by_platform": {k: float(np.mean(v)) for k, v in orc_plat_by.items()},
                       "weights_mean": {k: np.mean(v, axis=0).round(3).tolist() for k, v in orc_w.items()},
                       "learned_minus_oracle": float(o["mape_overall"]["platform_w"]["mean"] - np.mean(orc_plat)),
                       "average_minus_oracle": float(o["mape_overall"]["average"]["mean"] - np.mean(orc_plat))}

        # ---- D. 오차 분포(메모리 해석용이지만 세 대상 모두 기록)
        ape = {m: (np.abs(P[m] - y) / y * 100).mean(axis=0) for m in methods}   # 샘플별 시드 평균 APE
        dist = {}
        for m in ("xgb", "rf", "average", "platform_w"):
            a = np.sort(ape[m])[::-1]
            k = max(1, int(round(0.1 * len(a))))
            dist[m] = {"over10_pct": float((ape[m] > 10).mean() * 100), "over20_pct": float((ape[m] > 20).mean() * 100),
                       "top10pct_share": float(a[:k].sum() / a.sum() * 100), "median": float(np.median(ape[m]))}
        o["ape_distribution"] = dist
        fams = sorted(set(fam))
        o["mape_by_family"] = {f: {m: float(seed_mape(P[m], y, fam == f).mean()) for m in BASE + ["average", "platform_w"]}
                               for f in fams}
        o["family_n"] = {f: int((fam == f).sum()) for f in fams}

        # ---- E. 외부 폴드별 학습 가중치의 변동(시드 10 × 폴드 5)
        wv = {}
        for p in plats:
            W = np.array([fold[p] for seed_info in res[tgt]["fold_info"] for fold in seed_info["platform_w"]])
            wv[PLAT_KO[p]] = {b: {"mean": float(W[:, j].mean()), "sd": float(W[:, j].std(ddof=1)),
                                  "min": float(W[:, j].min()), "max": float(W[:, j].max())}
                              for j, b in enumerate(BASE)}
            wv[PLAT_KO[p]]["n_folds"] = int(len(W))
        o["weight_variation"] = wv
        out[tgt] = o

    path = os.path.join(RES, "smj_review_analysis.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)

    # ---- 화면 출력
    name = {"avg_train": "학습 시간", "avg_infer": "추론 시간", "peak_mem": "피크 메모리"}
    for tgt in TARGETS:
        o = out[tgt]
        print(f"\n=== {name[tgt]} (n={o['n']}, 최고 단일 {o['best_single']}) ===")
        print("  MAPE:", "  ".join(f"{m} {v['mean']:.2f}" for m, v in o["mape_overall"].items()))
        print("  중앙값 APE:", "  ".join(f"{m} {v:.2f}" for m, v in o["mdape_overall"].items()))
        pa = o["proposed_vs_average"]
        print(f"  제안 − 단순 평균: {pa['delta_mape_mean']:+.3f}±{pa['delta_mape_sd']:.3f}%p, 제안이 낮은 시드 {pa['proposed_lower_seeds']}/10,"
              f" 제안이 나은 구성 {pa['cfg']['a_better_cfg']}/{pa['cfg']['n_cfg']},"
              f" p(양측) {pa['cfg']['p_two_sided']:.2g}, p(제안 우세) {pa['cfg']['p_a_better']:.2g}, p(평균 우세) {pa['cfg']['p_b_better']:.2g}")
        for m in ("average", "platform_w", "global_w"):
            v = o[f"{m}_vs_best_single"]
            print(f"  {m} − 최고 단일: {v['delta_mape_mean']:+.3f}%p, 낮은 시드 {v['lower_seeds']}/10, 나은 구성 {v['cfg']['a_better_cfg']}/158,"
                  f" p(양측) {v['cfg']['p_two_sided']:.2g}, p(우세) {v['cfg']['p_a_better']:.2g}")
        print("  플랫폼별 MAPE (xgb/gb/rf | 평균 | 공통 | 제안) 와 조건별 차이:")
        for p, row in o["mape_by_platform"].items():
            c = o["conditions"][p]
            print(f"    {p:9s} {row['xgb']:.2f}/{row['gb']:.2f}/{row['rf']:.2f} | {row['average']:.2f} | {row['global_w']:.2f} | {row['platform_w']:.2f}"
                  f"   최고 단일 {c['best_single']}  평균−최고 {c['average_minus_best']:+.2f}  제안−최고 {c['proposed_minus_best']:+.2f}  제안−평균 {c['proposed_minus_average']:+.2f}")
        print("  오차 상관(xgb-gb / xgb-rf / gb-rf, 평균) · 같은 비중 평균 시 MSE 비:")
        for k, v in o["error_corr"].items():
            print(f"    {k:9s} {v['xgb_gb']:.3f} / {v['xgb_rf']:.3f} / {v['gb_rf']:.3f}  평균 {v['mean_pairwise']:.3f}  MSE 비 {v['avg_mse_ratio']:.3f}  로그 RMSE {v['log_rmse']}")
        oc = o["oracle"]
        print(f"  사후 최적: 플랫폼별 {oc['platform_w_mape']:.2f}  공통 {oc['global_w_mape']:.2f} | 학습된 제안 − 사후 최적 {oc['learned_minus_oracle']:+.2f}  단순 평균 − 사후 최적 {oc['average_minus_oracle']:+.2f}")
        print("    사후 최적 플랫폼별:", {k: round(v, 2) for k, v in oc["platform_w_mape_by_platform"].items()}, "가중치:", oc["weights_mean"])
        print("  오차 분포:", {m: {k: round(x, 1) for k, x in v.items()} for m, v in o["ape_distribution"].items()})
        print("  계열별 MAPE:", {f: {m: round(x, 2) for m, x in v.items()} for f, v in o["mape_by_family"].items()})
        print("  가중치 변동(평균±표준편차, 최소~최대):")
        for p, v in o["weight_variation"].items():
            print(f"    {p:9s} " + "  ".join(f"{b} {v[b]['mean']:.2f}±{v[b]['sd']:.2f} ({v[b]['min']:.2f}~{v[b]['max']:.2f})" for b in BASE))
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
