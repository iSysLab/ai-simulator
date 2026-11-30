"""탐색 실험 추가 분석 — 가중치를 절대 오차 기준으로 학습하면(평가 지표 MAPE에 더 가까운 기준) 달라지는지,
그리고 후보 구성의 쌍대 비교(같은 묶음의 단순 평균·하나 선택·최고 단일 대비).

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_pool_l1.py
산출: paper/smj/results/smj_pool_l1.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_diverse_pool import NAME, PLAT_KO, PLATS, RES, TARGETS, cfg_err, combine, mape, simplex_ls  # noqa: E402


def simplex_lad(O, z):
    """min Σ|z − O·w|, w ≥ 0, Σw = 1 (선형계획)."""
    n, k = O.shape
    if n < k or k == 1:
        return np.full(k, 1.0 / k)
    c = np.concatenate([np.zeros(k), np.ones(n)])
    A = np.block([[O, -np.eye(n)], [-O, -np.eye(n)]])
    b = np.concatenate([z, -z])
    Aeq = np.concatenate([np.ones(k), np.zeros(n)])[None, :]
    r = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0], bounds=[(0, 1)] * k + [(0, None)] * n, method="highs")
    w = np.clip(r.x[:k], 0, None) if r.success else np.full(k, 1.0 / k)
    return w / w.sum()


def comb(name, O, z, plat, fam, groups, P, plat_te, fam_te, seed):
    if name == "gw_l1":
        return P @ simplex_lad(O, z)
    if name == "pw_l1":
        g = simplex_lad(O, z)
        W = {p: simplex_lad(O[plat == p], z[plat == p]) for p in np.unique(plat)}
        return np.sum(P * np.array([W.get(p, g) for p in plat_te]), axis=1)
    if name == "sel1":
        return P[:, int(np.argmin(np.mean((O - z[:, None]) ** 2, axis=0)))]
    if name == "sel1_l1":
        return P[:, int(np.argmin(np.mean(np.abs(O - z[:, None]), axis=0)))]
    return combine(name, O, z, plat, fam, groups, P, plat_te, fam_te, seed)


POOLS = {"T3(원고)": ["xgb", "gb", "rf"], "T3+gpr+mlp": ["xgb", "gb", "rf", "gpr", "mlp"],
         "xgb+et+gpr+mlp": ["xgb", "et", "gpr", "mlp"], "et+gpr+mlp": ["et", "gpr", "mlp"]}
COMBS = ["avg", "median", "gw", "pw", "gw_l1", "pw_l1", "sel1", "sel1_l1"]


def main():
    out = {}
    for tgt in TARGETS:
        z = np.load(os.path.join(RES, f"pool_{tgt}.npz"), allow_pickle=True)
        names = [str(x) for x in z["names"]]
        y, plat, fam, groups, pred, oof, fold = z["y"], z["plat"], z["fam"], z["groups"], z["pred"], z["oof"], z["fold"]
        S, n, _ = pred.shape
        zz = np.log(y)
        res, keep = {}, {}
        for pname, members in POOLS.items():
            cols = [names.index(b) for b in members]
            for c in COMBS:
                pl = np.zeros((S, n))
                for s in range(S):
                    for f in range(5):
                        te = fold[s] == f
                        tr = ~te
                        pl[s, te] = comb(c, oof[s, f][tr][:, cols], zz[tr], plat[tr], fam[tr], groups[tr],
                                         pred[s][te][:, cols], plat[te], fam[te], s)
                keep[(pname, c)] = pl
                res[f"{pname} | {c}"] = float(np.mean([mape(pl[s], y) for s in range(S)]))
        out[tgt] = {"mape": res}
        print(f"\n=== {NAME[tgt]} ===")
        print("  " + " " * 16 + "".join(f"{c:>9s}" for c in COMBS))
        for pname in POOLS:
            print(f"  {pname:16s}" + "".join(f"{res[f'{pname} | {c}']:9.2f}" for c in COMBS))

        def pair(a, b, la, lb):
            pa = np.array([mape(a[s], y) for s in range(S)])
            pb = np.array([mape(b[s], y) for s in range(S)])
            ca, cb = cfg_err(a, y, groups), cfg_err(b, y, groups)
            p = float(wilcoxon(ca, cb).pvalue)
            print(f"    {la} − {lb}: {float((pa - pb).mean()):+.2f}%p | 낮은 시드 {int((pa < pb).sum())}/{S} | 더 정확한 구성 {int((ca < cb).sum())}/158 | p={p:.1e}")
            return {"delta": float((pa - pb).mean()), "wins": int((pa < pb).sum()), "cfg_better": int((ca < cb).sum()), "p": p}
        cmp = {}
        single = {b: pred[:, :, names.index(b)] for b in names}
        best = min(names, key=lambda b: np.mean([mape(single[b][s], y) for s in range(S)]))
        for pname in ("T3+gpr+mlp", "xgb+et+gpr+mlp"):
            for c in ("pw", "pw_l1"):
                print(f"  [{pname} · {c}]")
                me = keep[(pname, c)]
                cmp[f"{pname}|{c}"] = {
                    "vs_own_avg": pair(me, keep[(pname, "avg")], "제안", "같은 묶음 단순 평균"),
                    "vs_sel1": pair(me, keep[(pname, "sel1")], "제안", "하나 선택"),
                    "vs_best_single": pair(me, single[best], "제안", f"최고 단일({best})"),
                    "vs_xgb": pair(me, single["xgb"], "제안", "XGB"),
                    "vs_paper": pair(me, keep[("T3(원고)", "pw")], "제안", "원고 제안(트리 3종)")}
        out[tgt]["compare"] = cmp
        out[tgt]["best_single"] = best
    json.dump(out, open(os.path.join(RES, "smj_pool_l1.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
