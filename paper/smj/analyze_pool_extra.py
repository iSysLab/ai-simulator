"""탐색 실험 추가 분석 — (1) 후보 묶음 × 결합 방법과 '교차검증으로 단일 모델 하나를 고르는 방식'의 비교,
(2) 이종 묶음에서 학습된 가중치, (3) 트리와 매끄러운 모델의 오차가 학습 범위 안·밖에서 어떻게 다른지.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_pool_extra.py
산출: paper/smj/results/smj_pool_extra.json
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_diverse_pool import (NAME, PLAT_KO, PLATS, RES, TARGETS, cfg_err, combine, mape, plat_weights,  # noqa: E402
                                  simplex_ls)

POOLS = {
    "T3(원고)": ["xgb", "gb", "rf"],
    "T3+gpr+mlp": ["xgb", "gb", "rf", "gpr", "mlp"],
    "T3+S3": ["xgb", "gb", "rf", "svr", "mlp", "gpr"],
    "xgb+et+gpr+mlp": ["xgb", "et", "gpr", "mlp"],
    "et+gpr+mlp": ["et", "gpr", "mlp"],
    "xgb+rf+et+S3": ["xgb", "rf", "et", "svr", "mlp", "gpr"],
    "전체11": ["xgb", "gb", "rf", "et", "xgb_pp", "ridge", "loglin", "knn", "svr", "mlp", "gpr"],
}
COMBS = ["avg", "median", "gw", "pw", "pw_s200", "fw", "sel1", "sel1_p"]


def comb2(name, O, z, plat, fam, groups, P, plat_te, fam_te, seed):
    if name == "sel1":            # 내부 교차검증 오차가 가장 작은 단일 모델 하나
        return P[:, int(np.argmin(np.mean((O - z[:, None]) ** 2, axis=0)))]
    if name == "sel1_p":          # 플랫폼마다 하나
        g = int(np.argmin(np.mean((O - z[:, None]) ** 2, axis=0)))
        ch = {p: int(np.argmin(np.mean((O[plat == p] - z[plat == p, None]) ** 2, axis=0))) for p in np.unique(plat)}
        return P[np.arange(len(P)), np.array([ch.get(p, g) for p in plat_te])]
    return combine(name, O, z, plat, fam, groups, P, plat_te, fam_te, seed)


def main():
    out = {}
    for tgt in TARGETS:
        z = np.load(os.path.join(RES, f"pool_{tgt}.npz"), allow_pickle=True)
        names = [str(x) for x in z["names"]]
        y, plat, fam, groups = z["y"], z["plat"], z["fam"], z["groups"]
        pred, oof, fold = z["pred"], z["oof"], z["fold"]
        S, n, L = pred.shape
        zz = np.log(y)
        plats = [p for p in PLATS if p in set(plat)]
        o = {}
        single = {b: float(np.mean([mape(pred[s][:, j], y) for s in range(S)])) for j, b in enumerate(names)}
        best = min(single, key=single.get)
        ref_best = pred[:, :, names.index(best)]
        res, choice, weights = {}, {}, {}
        for pname, members in POOLS.items():
            cols = [names.index(b) for b in members]
            for c in COMBS:
                pl = np.zeros((S, n))
                for s in range(S):
                    for f in range(5):
                        te = fold[s] == f
                        tr = ~te
                        pl[s, te] = comb2(c, oof[s, f][tr][:, cols], zz[tr], plat[tr], fam[tr], groups[tr],
                                          pred[s][te][:, cols], plat[te], fam[te], s)
                per = np.array([mape(pl[s], y) for s in range(S)])
                bper = np.array([mape(ref_best[s], y) for s in range(S)])
                ca, cb = cfg_err(pl, y, groups), cfg_err(ref_best, y, groups)
                res[f"{pname} | {c}"] = {"mape": float(per.mean()), "sd": float(per.std(ddof=1)),
                                         "vs_best_single": {"delta": float((per - bper).mean()), "wins": int((per < bper).sum()),
                                                            "p": float(wilcoxon(ca, cb).pvalue) if np.any(ca != cb) else None}}
            # 어떤 모델이 뽑혔는가(전체 기준 선택) · 학습된 가중치(공통·플랫폼별)
            pick = {}
            gw, pw = [], {PLAT_KO[p]: [] for p in plats}
            for s in range(S):
                for f in range(5):
                    tr = fold[s] != f
                    O = oof[s, f][tr][:, cols]
                    b = members[int(np.argmin(np.mean((O - zz[tr][:, None]) ** 2, axis=0)))]
                    pick[b] = pick.get(b, 0) + 1
                    gw.append(simplex_ls(O, zz[tr]))
                    W, _ = plat_weights(O, zz[tr], plat[tr], 0.0)
                    for p in plats:
                        pw[PLAT_KO[p]].append(W[p])
            choice[pname] = pick
            weights[pname] = {"global": dict(zip(members, np.mean(gw, axis=0).round(3).tolist())),
                              "by_platform": {k: dict(zip(members, np.mean(v, axis=0).round(3).tolist())) for k, v in pw.items()}}
        o.update({"single": single, "best_single": best, "pools": res, "sel1_choice": choice, "weights": weights})
        out[tgt] = o
        print(f"\n================ {NAME[tgt]} — 최고 단일 {best} {single[best]:.2f} ================")
        print("  " + " " * 16 + "".join(f"{c:>9s}" for c in COMBS))
        for pname in POOLS:
            print(f"  {pname:16s}" + "".join(f"{res[f'{pname} | {c}']['mape']:9.2f}" for c in COMBS))
        for pname in ("T3+gpr+mlp", "xgb+et+gpr+mlp", "xgb+rf+et+S3"):
            w = weights[pname]
            print(f"  [{pname}] 선택된 단일 모델 횟수(50폴드): {choice[pname]}")
            print(f"     공통 가중치: {w['global']}")
            for k, v in w["by_platform"].items():
                print(f"     {k}: {v}")
            for c in ("gw", "pw", "fw", "sel1"):
                v = res[f"{pname} | {c}"]["vs_best_single"]
                print(f"     {c} − 최고 단일: {v['delta']:+.2f} (낮은 시드 {v['wins']}/{S}, p={v['p']:.2g})")
    json.dump(out, open(os.path.join(RES, "smj_pool_extra.json"), "w"), ensure_ascii=False, indent=1)

    # ---- (3) 학습 범위 안·밖
    try:
        from run_smj_experiments import load_data
        from train_merged import NUMERIC
    except Exception as e:  # 데이터가 없으면 건너뜀
        print("범위 분석 생략:", e)
        return
    data = load_data()
    print("\n=== 검증 구성이 같은 계열의 학습 구성 범위(FLOPs) 안에 있는가에 따른 MAPE(%) ===")
    rng_out = {}
    for tgt in TARGETS:
        z = np.load(os.path.join(RES, f"pool_{tgt}.npz"), allow_pickle=True)
        names = [str(x) for x in z["names"]]
        y, plat, fam, groups, pred, fold = z["y"], z["plat"], z["fam"], z["groups"], z["pred"], z["fold"]
        d = data[tgt]
        assert np.array_equal(d["groups"], groups)
        lf = np.log10(1.0 + d["X"][:, NUMERIC.index("flops")])
        lp = d["X"][:, NUMERIC.index("log_total_params")]
        S = pred.shape[0]
        inside = np.zeros((S, len(y)), bool)
        gap = np.zeros((S, len(y)))
        for s in range(S):
            for f in range(5):
                te = fold[s] == f
                tr = ~te
                for fm in np.unique(fam):
                    a, b = tr & (fam == fm), te & (fam == fm)
                    if not b.any():
                        continue
                    lo, hi = lf[a].min(), lf[a].max()
                    inside[s, b] = (lf[b] >= lo) & (lf[b] <= hi)
                    # 같은 계열 학습 구성 중 가장 가까운 것과의 거리(FLOPs·파라미터 수 로그 공간)
                    A = np.unique(np.column_stack([lf[a], lp[a]]), axis=0)
                    B = np.column_stack([lf[b], lp[b]])
                    gap[s, b] = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(axis=1)
        row = {"inside_share": float(inside.mean() * 100)}
        q = np.quantile(gap, [1 / 3, 2 / 3])
        for b in ("xgb", "rf", "et", "gpr", "mlp", "svr"):
            ape = np.abs(np.exp(pred[:, :, names.index(b)]) - y) / y * 100
            row[b] = {"inside": float(ape[inside].mean()), "outside": float(ape[~inside].mean()),
                      "near": float(ape[gap <= q[0]].mean()), "mid": float(ape[(gap > q[0]) & (gap <= q[1])].mean()),
                      "far": float(ape[gap > q[1]].mean())}
        rng_out[tgt] = row
        print(f"  {NAME[tgt]} (범위 안 {row['inside_share']:.0f}%): " + " | ".join(
            f"{b} 안 {row[b]['inside']:.1f} 밖 {row[b]['outside']:.1f}" for b in ("xgb", "et", "gpr", "mlp")))
        print("     가장 가까운 학습 구성까지의 거리 3분위(가까움/중간/멂): " + " | ".join(
            f"{b} {row[b]['near']:.1f}/{row[b]['mid']:.1f}/{row[b]['far']:.1f}" for b in ("xgb", "et", "gpr", "mlp")))
    out["range"] = rng_out
    json.dump(out, open(os.path.join(RES, "smj_pool_extra.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
