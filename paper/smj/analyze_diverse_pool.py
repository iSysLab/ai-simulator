"""탐색 실험 분석 — run_diverse_pool.py가 저장한 예측으로 기반 모델과 결합 방법을 비교한다(재학습 없음).

  1. 기반 모델별 오차(전체·플랫폼별·계열 동일 비중)와 모델 간 오차 상관
  2. 모델 묶음(pool) × 결합 방법별 MAPE — 결합 가중치·선택은 모두 외부 학습 폴드의 내부 교차검증 예측으로만 정한다
  3. 기준(원고의 XGB·GB·RF 단순 평균, 원고의 제안 모델)과의 쌍대 비교: 시드별 우열, 구성 단위 Wilcoxon
  4. 탐색(시드 0~4)에서 고른 조합을 확인용 시드(5~9)에서 다시 본다
  5. 계열 제외(학습에 없던 계열) 예측, 플랫폼 선택 정확도

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_diverse_pool.py
산출: paper/smj/results/smj_pool_analysis.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "paper", "smj", "results")
TARGETS = ["avg_train", "avg_infer", "peak_mem"]
NAME = {"avg_train": "학습 시간", "avg_infer": "추론 시간", "peak_mem": "피크 메모리"}
PLATS = ["Desktop CPU", "CUDA", "Mac CPU", "MPS"]
PLAT_KO = {"Desktop CPU": "x86 CPU", "CUDA": "CUDA GPU", "Mac CPU": "ARM CPU", "MPS": "MPS"}
FAM_KO = {"simple_ann": "ANN", "simple_cnn": "CNN", "resnet_mnist": "ResNet", "mobilenet_mnist": "MobileNet",
          "transformer": "ViT", "gan": "GAN"}

POOLS = {
    "T3(원고)": ["xgb", "gb", "rf"],
    "T3+et": ["xgb", "gb", "rf", "et"],
    "T3+xgb_pp": ["xgb", "gb", "rf", "xgb_pp"],
    "T3+ridge": ["xgb", "gb", "rf", "ridge"],
    "T3+loglin": ["xgb", "gb", "rf", "loglin"],
    "T3+knn": ["xgb", "gb", "rf", "knn"],
    "T3+svr": ["xgb", "gb", "rf", "svr"],
    "T3+mlp": ["xgb", "gb", "rf", "mlp"],
    "T3+gpr": ["xgb", "gb", "rf", "gpr"],
    "트리5": ["xgb", "gb", "rf", "et", "xgb_pp"],
    "S3(svr·mlp·gpr)": ["svr", "mlp", "gpr"],
    "mlp+gpr": ["mlp", "gpr"],
    "T3+S3": ["xgb", "gb", "rf", "svr", "mlp", "gpr"],
    "트리5+S3": ["xgb", "gb", "rf", "et", "xgb_pp", "svr", "mlp", "gpr"],
    "전체11": ["xgb", "gb", "rf", "et", "xgb_pp", "ridge", "loglin", "knn", "svr", "mlp", "gpr"],
}
COMBINERS = ["avg", "median", "gw", "pw", "pw_s200", "pw_scv", "inv", "inv_p", "topk", "greedy", "fw"]
COMB_KO = {"avg": "단순 평균", "median": "중앙값", "gw": "공통 가중", "pw": "플랫폼별 가중", "pw_s200": "플랫폼별 가중(평균 쪽으로 당김 200)",
           "pw_scv": "플랫폼별 가중(당김 강도 교차검증)", "inv": "오차 역수 가중", "inv_p": "플랫폼별 오차 역수 가중",
           "topk": "상위 k개 평균", "greedy": "순차 선택", "fw": "계열별 가중"}


def simplex_ls(O, z):
    k = O.shape[1]
    if len(z) < k or k == 1:
        return np.full(k, 1.0 / k)
    res = minimize(lambda w: np.sum((z - O @ w) ** 2), np.full(k, 1.0 / k),
                   jac=lambda w: -2.0 * O.T @ (z - O @ w), method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}])
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def plat_weights(O, z, plat, kappa):
    """플랫폼별 가중치를 동일 비중 쪽으로 kappa(샘플 수 단위)만큼 당긴다. kappa=0이면 원고의 플랫폼별 가중."""
    k = O.shape[1]
    u = np.full(k, 1.0 / k)
    W = {}
    for p in np.unique(plat):
        m = plat == p
        if np.isinf(kappa):
            W[p] = u
        else:
            W[p] = (m.sum() * simplex_ls(O[m], z[m]) + kappa * u) / (m.sum() + kappa)
    return W, simplex_ls(O, z)


def apply_pw(W, glob, P, plat):
    return np.sum(P * np.array([W.get(p, glob) for p in plat]), axis=1)


def greedy_weights(O, z, max_pick=30):
    """순차 선택(같은 모델을 여러 번 고를 수 있음): 평균 오차가 줄어드는 동안 모델을 하나씩 더한다."""
    k = O.shape[1]
    counts, cur, best = np.zeros(k), np.zeros(len(z)), np.inf
    for t in range(max_pick):
        errs = [np.mean((z - (cur * t + O[:, j]) / (t + 1)) ** 2) for j in range(k)]
        j = int(np.argmin(errs))
        if t > 0 and errs[j] >= best - 1e-12:
            break
        counts[j] += 1
        cur = (cur * t + O[:, j]) / (t + 1)
        best = errs[j]
    return counts / counts.sum()


def combine(name, O, z, plat, fam, groups, P, plat_te, fam_te, seed):
    k = O.shape[1]
    if name == "avg":
        return P.mean(axis=1)
    if name == "median":
        return np.median(P, axis=1)
    if name == "gw":
        return P @ simplex_ls(O, z)
    if name == "pw":
        W, g = plat_weights(O, z, plat, 0.0)
        return apply_pw(W, g, P, plat_te)
    if name == "pw_s200":
        W, g = plat_weights(O, z, plat, 200.0)
        return apply_pw(W, g, P, plat_te)
    if name == "pw_scv":
        kappas = [0.0, 50.0, 200.0, 800.0, np.inf]
        sse = np.zeros(len(kappas))
        for a, b in GroupKFold(4, shuffle=True, random_state=seed).split(O, z, groups):
            for i, kp in enumerate(kappas):
                W, g = plat_weights(O[a], z[a], plat[a], kp)
                sse[i] += np.sum((apply_pw(W, g, O[b], plat[b]) - z[b]) ** 2)
        W, g = plat_weights(O, z, plat, kappas[int(np.argmin(sse))])
        return apply_pw(W, g, P, plat_te)
    if name == "inv":
        w = 1.0 / np.mean((O - z[:, None]) ** 2, axis=0)
        return P @ (w / w.sum())
    if name == "inv_p":
        g = 1.0 / np.mean((O - z[:, None]) ** 2, axis=0)
        W = {}
        for p in np.unique(plat):
            m = plat == p
            w = 1.0 / np.mean((O[m] - z[m, None]) ** 2, axis=0)
            W[p] = w / w.sum()
        return apply_pw(W, g / g.sum(), P, plat_te)
    if name == "topk":
        order = np.argsort(np.mean((O - z[:, None]) ** 2, axis=0))
        errs = [np.mean((O[:, order[:j]].mean(axis=1) - z) ** 2) for j in range(1, k + 1)]
        j = int(np.argmin(errs)) + 1
        return P[:, order[:j]].mean(axis=1)
    if name == "greedy":
        return P @ greedy_weights(O, z)
    if name == "fw":
        g = simplex_ls(O, z)
        W = {}
        for f in np.unique(fam):
            m = fam == f
            W[f] = (m.sum() * simplex_ls(O[m], z[m]) + 30.0 * g) / (m.sum() + 30.0)
        return np.sum(P * np.array([W.get(f, g) for f in fam_te]), axis=1)
    raise ValueError(name)


def mape(p_log, y, m=None):
    a = np.abs(np.exp(p_log) - y) / y * 100
    return float(a.mean() if m is None else a[m].mean())


def cfg_err(pl, y, groups):
    """구성별 |ln 오차|(시드·플랫폼 평균). pl: (시드, 샘플) 로그 예측."""
    e = np.abs(pl - np.log(y)).mean(axis=0)
    return np.array([e[groups == g].mean() for g in np.unique(groups)])


def main():
    out = {}
    for tgt in TARGETS:
        path = os.path.join(RES, f"pool_{tgt}.npz")
        if not os.path.exists(path):
            print("없음:", path)
            continue
        z = np.load(path, allow_pickle=True)
        names = [str(x) for x in z["names"]]
        y, plat, fam, groups = z["y"], z["plat"], z["fam"], z["groups"]
        pred, oof, fold = z["pred"], z["oof"], z["fold"]
        S, n, L = pred.shape
        zz = np.log(y)
        plats = [p for p in PLATS if p in set(plat)]
        o = {"n": int(n), "seeds": int(S), "learners": names}

        # ---- 1. 기반 모델별 오차
        single = {}
        for j, b in enumerate(names):
            per = np.array([mape(pred[s][:, j], y) for s in range(S)])
            ape = np.abs(np.exp(pred[:, :, j]) - y) / y * 100
            single[b] = {"mape": float(per.mean()), "sd": float(per.std(ddof=1)),
                         "by_platform": {PLAT_KO[p]: float(np.mean([mape(pred[s][:, j], y, plat == p) for s in range(S)])) for p in plats},
                         "family_macro": float(np.mean([np.mean([mape(pred[s][:, j], y, fam == f) for s in range(S)]) for f in sorted(set(fam))])),
                         "by_family": {FAM_KO[f]: float(np.mean([mape(pred[s][:, j], y, fam == f) for s in range(S)])) for f in sorted(set(fam))},
                         "within20": float((ape <= 20).mean() * 100), "over50": float((ape > 50).mean() * 100),
                         "p90": float(np.mean(np.percentile(ape, 90, axis=1)))}
        o["single"] = single
        E = pred - zz[None, :, None]
        corr = np.mean([np.corrcoef(E[s].T) for s in range(S)], axis=0)
        o["error_corr"] = {a: {b: float(corr[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)}

        # ---- 2. 묶음 × 결합 방법
        comb_pred = {}
        for pname, members in POOLS.items():
            cols = [names.index(b) for b in members]
            for c in COMBINERS:
                pl = np.zeros((S, n))
                for s in range(S):
                    for f in range(5):
                        te = fold[s] == f
                        tr = ~te
                        O, P = oof[s, f][tr][:, cols], pred[s][te][:, cols]
                        pl[s, te] = combine(c, O, zz[tr], plat[tr], fam[tr], groups[tr], P, plat[te], fam[te], s)
                comb_pred[(pname, c)] = pl
        ref_avg = comb_pred[("T3(원고)", "avg")]
        ref_pw = comb_pred[("T3(원고)", "pw")]
        best_single = min(names, key=lambda b: single[b]["mape"])
        ref_best = pred[:, :, names.index(best_single)]
        o["best_single"] = best_single
        rows = {}
        for (pname, c), pl in comb_pred.items():
            per = np.array([mape(pl[s], y) for s in range(S)])
            ape = np.abs(np.exp(pl) - y) / y * 100
            row = {"mape": float(per.mean()), "sd": float(per.std(ddof=1)), "mape_explore": float(per[:S // 2].mean()),
                   "mape_confirm": float(per[S // 2:].mean()),
                   "family_macro": float(np.mean([np.mean([mape(pl[s], y, fam == f) for s in range(S)]) for f in sorted(set(fam))])),
                   "by_platform": {PLAT_KO[p]: float(np.mean([mape(pl[s], y, plat == p) for s in range(S)])) for p in plats},
                   "within20": float((ape <= 20).mean() * 100), "over50": float((ape > 50).mean() * 100),
                   "p90": float(np.mean(np.percentile(ape, 90, axis=1)))}
            for rname, ref in (("vs_T3avg", ref_avg), ("vs_T3pw", ref_pw), ("vs_best_single", ref_best)):
                rper = np.array([mape(ref[s], y) for s in range(S)])
                ca, cb = cfg_err(pl, y, groups), cfg_err(ref, y, groups)
                row[rname] = {"delta": float((per - rper).mean()), "wins": int((per < rper).sum()),
                              "cfg_better": int((ca < cb).sum()),
                              "p": float(wilcoxon(ca, cb).pvalue) if np.any(ca != cb) else None}
            rows[f"{pname} | {c}"] = row
        o["pools"] = rows

        # ---- 5a. 플랫폼 선택 정확도(시간 대상)
        if tgt != "peak_mem":
            cfg = np.unique(groups)
            idx = {p: np.array([np.where((groups == g) & (plat == p))[0][0] for g in cfg]) for p in plats}
            Y = np.column_stack([y[idx[p]] for p in plats])
            dec = {}
            cand = {"xgb": pred[:, :, names.index("xgb")], best_single: ref_best, "T3 단순 평균": ref_avg, "T3 플랫폼별 가중(원고)": ref_pw}
            for key in ("S3(svr·mlp·gpr) | avg", "T3+S3 | pw", "T3+S3 | greedy", "전체11 | greedy", "mlp+gpr | avg"):
                pn, c = key.split(" | ")
                cand[key] = comb_pred[(pn, c)]
            for key, pl in cand.items():
                acc, reg = [], []
                for s in range(S):
                    Q = np.column_stack([pl[s][idx[p]] for p in plats])
                    b = Q.argmin(axis=1)
                    acc.append((b == Y.argmin(axis=1)).mean() * 100)
                    reg.append(np.mean(Y[np.arange(len(cfg)), b] / Y.min(axis=1) - 1) * 100)
                dec[key] = {"fastest_acc": float(np.mean(acc)), "regret": float(np.mean(reg))}
            o["decision"] = dec
        out[tgt] = o

        # ---- 화면 출력
        print(f"\n================ {NAME[tgt]} (n={n}, 시드 {S}) ================")
        print("기반 모델별 MAPE(%) [계열 동일 비중 | ±20% 이내 | 50% 초과 | 플랫폼별]")
        for b in sorted(names, key=lambda b: single[b]["mape"]):
            v = single[b]
            print(f"  {b:7s} {v['mape']:6.2f} ±{v['sd']:.2f} [{v['family_macro']:6.2f} | {v['within20']:5.1f} | {v['over50']:4.1f} | "
                  + " ".join(f"{k} {x:.1f}" for k, x in v["by_platform"].items()) + "]")
        key = [b for b in ("xgb", "gb", "rf", "et", "svr", "mlp", "gpr") if b in names]
        print("오차 상관:", " ".join(f"{a}-{b} {corr[names.index(a), names.index(b)]:.2f}" for i, a in enumerate(key) for b in key[i + 1:]))
        print("묶음 × 결합 방법 MAPE(%) — 괄호는 (원고 T3 단순 평균 대비 차이, 낮은 시드 수/전체)")
        hdr = "  " + " " * 18 + "".join(f"{c:>10s}" for c in COMBINERS)
        print(hdr)
        for pname in POOLS:
            print(f"  {pname:18s}" + "".join(f"{rows[f'{pname} | {c}']['mape']:10.2f}" for c in COMBINERS))
        top = sorted(rows.items(), key=lambda kv: kv[1]["mape_explore"])[:8]
        print("탐색(시드 0~4)에서 가장 낮은 8개 → 확인(시드 5~9):")
        for k2, v in top:
            print(f"  {k2:34s} 탐색 {v['mape_explore']:.2f} → 확인 {v['mape_confirm']:.2f} | 전체 {v['mape']:.2f}±{v['sd']:.2f}"
                  f" | T3 단순 평균 대비 {v['vs_T3avg']['delta']:+.2f} ({v['vs_T3avg']['wins']}/{S}, 구성 {v['vs_T3avg']['cfg_better']}/158, p={v['vs_T3avg']['p']:.1e})"
                  f" | 최고 단일({best_single}) 대비 {v['vs_best_single']['delta']:+.2f} ({v['vs_best_single']['wins']}/{S}, p={v['vs_best_single']['p']:.1e})")
        if "decision" in o:
            print("가장 빠른 플랫폼 정답률(%) / 손해(%):", {k2: (round(v["fastest_acc"], 1), round(v["regret"], 2)) for k2, v in o["decision"].items()})

    # ---- 5b. 계열 제외
    lofo = {}
    for tgt in TARGETS:
        path = os.path.join(RES, f"pool_lofo_{tgt}.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path, allow_pickle=True)
        names = [str(x) for x in z["names"]]
        y, fam, pred = z["y"], z["fam"], z["pred"]
        zz = np.log(y)
        tab = {}
        for f in sorted(set(fam)):
            m = fam == f
            row = {}
            for j, b in enumerate(names):
                row[b] = {"mape": mape(pred[m, j], y[m]),
                          "r2": float(1 - np.sum((pred[m, j] - zz[m]) ** 2) / np.sum((zz[m] - zz[m].mean()) ** 2))}
            for pname in ("T3(원고)", "S3(svr·mlp·gpr)", "T3+S3"):
                cols = [names.index(b) for b in POOLS[pname]]
                pl = pred[m][:, cols].mean(axis=1)
                row[pname + " 평균"] = {"mape": mape(pl, y[m]), "r2": float(1 - np.sum((pl - zz[m]) ** 2) / np.sum((zz[m] - zz[m].mean()) ** 2))}
            tab[FAM_KO[f]] = row
        lofo[tgt] = tab
        print(f"\n=== 계열 제외 · {NAME[tgt]} — MAPE(%) / ln 결정계수 ===")
        cols_show = ["xgb", "rf", "et", "loglin", "ridge", "knn", "svr", "mlp", "gpr", "T3(원고) 평균", "S3(svr·mlp·gpr) 평균"]
        for f, row in tab.items():
            print(f"  {f:10s} " + "  ".join(f"{c.split('(')[0]} {row[c]['mape']:.0f}/{row[c]['r2']:.2f}" for c in cols_show if c in row))
    out["lofo"] = lofo
    path = os.path.join(RES, "smj_pool_analysis.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
