"""제안 구성을 여러 각도에서 잘게 나눠 본다(저장된 예측만 사용, 재학습 없음).

제안 구성: 기반 모델 XGB·ExtraTrees·GPR·MLP, 플랫폼별 가중치(0 이상, 합 1)를 절대 오차 기준으로 학습.
비교 기준: 원고의 제안(트리 3종, 플랫폼별 가중·제곱 오차), 같은 묶음의 단순 평균, 교차검증으로 하나 고르기, 단일 모델.

조각: 1 새 시드 확인 / 2 단계별 기여·묶음에서 하나씩 빼기 / 3 플랫폼·계열·크기별 분해 / 4 가장 크게 틀린 구성 /
      5 가중치와 안정성 / 6 구성 재표집 신뢰구간 / 7 플랫폼 선택 / 8 새 계열·새 플랫폼 / 9 데이터 양 /
      10 피처 로그 변환의 몫 / 11 MLP 초기값·GPR 불확실성

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_final_method.py
산출: paper/smj/results/smj_final_method.json
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_diverse_pool import FAM_KO, NAME, PLAT_KO, PLATS, RES, TARGETS, cfg_err, mape, simplex_ls  # noqa: E402
from analyze_pool_l1 import simplex_lad  # noqa: E402

FINAL4 = ["xgb", "et", "gpr", "mlp"]
T3 = ["xgb", "gb", "rf"]
OUT = {}


def load(name):
    p = os.path.join(RES, name)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def ensemble(names, pred, oof, fold, members, mode, zz, plat, collect=None):
    """(시드, 샘플) 로그 예측. collect에 가중치(또는 고른 모델)를 모은다.

    mode: avg(단순 평균) | sel1(제곱 오차로 하나 고르기) | sel1_l1(절대 오차로 하나 고르기)
          | gw_l1·gw_l2(공통 가중, 절대·제곱 오차) | pw_l1·pw_l2(플랫폼별 가중, 절대·제곱 오차)
    """
    cols = [names.index(b) for b in members]
    S, n = pred.shape[0], pred.shape[1]
    out = np.zeros((S, n))
    fit = simplex_lad if mode.endswith("l1") else simplex_ls
    for s in range(S):
        for f in np.unique(fold[s]):
            te = fold[s] == f
            O_all = oof[s, f][:, cols]
            tr = ~te & ~np.isnan(O_all[:, 0])
            O, z, P = O_all[tr], zz[tr], pred[s][te][:, cols]
            if mode == "avg":
                out[s, te] = P.mean(axis=1)
            elif mode in ("sel1", "sel1_l1"):
                loss = np.mean(np.abs(O - z[:, None]), axis=0) if mode == "sel1_l1" else np.mean((O - z[:, None]) ** 2, axis=0)
                k = int(np.argmin(loss))
                out[s, te] = P[:, k]
                if collect is not None:
                    collect.setdefault("_pick", []).append(k)
            elif mode in ("gw_l1", "gw_l2"):
                g = fit(O, z)
                out[s, te] = P @ g
                if collect is not None:
                    collect.setdefault("_all", []).append(g)
            else:
                g = fit(O, z)
                W = {p: fit(O[plat[tr] == p], z[plat[tr] == p]) for p in np.unique(plat[tr])}
                out[s, te] = np.sum(P * np.array([W.get(p, g) for p in plat[te]]), axis=1)
                if collect is not None:
                    for p, w in W.items():
                        collect.setdefault(p, []).append(w)
    return out


def seed_mape(pl, y, m=None):
    return np.array([mape(pl[s], y, m) for s in range(pl.shape[0])])


def pair(a, b, y, groups):
    pa, pb = seed_mape(a, y), seed_mape(b, y)
    ca, cb = cfg_err(a, y, groups), cfg_err(b, y, groups)
    return {"delta": float((pa - pb).mean()), "wins": int((pa < pb).sum()), "n_seeds": int(len(pa)),
            "cfg_better": int((ca < cb).sum()), "p": float(wilcoxon(ca, cb).pvalue) if np.any(ca != cb) else None}


def fmt_pair(v):
    return f"{v['delta']:+.2f}%p ({v['wins']}/{v['n_seeds']} 시드, 구성 {v['cfg_better']}/158, p={v['p']:.1e})"


def main():
    rng = np.random.default_rng(0)
    try:
        from run_smj_experiments import load_data
        data = load_data()
    except Exception as e:
        data = None
        print("피처를 읽지 못해 범위 분석은 생략:", e)

    for tgt in TARGETS:
        z = load(f"pool_{tgt}.npz")
        names = [str(x) for x in z["names"]]
        y, plat, fam, groups, pred, oof, fold = z["y"], z["plat"], z["fam"], z["groups"], z["pred"], z["oof"], z["fold"]
        S, n, _ = pred.shape
        zz = np.log(y)
        plats = [p for p in PLATS if p in set(plat)]
        fams = sorted(set(fam))
        cfg = np.unique(groups)
        o = {}
        print(f"\n\n################ {NAME[tgt]} (n={n}) ################")

        W_new, W_old = {}, {}
        M = {"제안": ensemble(names, pred, oof, fold, FINAL4, "pw_l1", zz, plat, W_new),
             "같은 묶음 단순 평균": ensemble(names, pred, oof, fold, FINAL4, "avg", zz, plat),
             "같은 묶음 하나 고르기": ensemble(names, pred, oof, fold, FINAL4, "sel1", zz, plat),
             "제곱 오차 가중": ensemble(names, pred, oof, fold, FINAL4, "pw_l2", zz, plat),
             "공통 가중(절대 오차)": ensemble(names, pred, oof, fold, FINAL4, "gw_l1", zz, plat),
             "원고 제안(트리 3종)": ensemble(names, pred, oof, fold, T3, "pw_l2", zz, plat, W_old)}
        for b in ("xgb", "et", "gpr", "mlp", "rf", "gb"):
            M[b] = pred[:, :, names.index(b)]
        best = min(("xgb", "et", "gpr", "mlp"), key=lambda b: seed_mape(M[b], y).mean())

        # ---- 1. 새 시드 확인
        c = load(f"poolconfirm_{tgt}.npz")
        print("[1] 탐색에 쓴 시드(0~9)와 새 시드(10~19)")
        row1 = {k: float(seed_mape(v, y).mean()) for k, v in M.items()}
        if c is not None:
            cn = [str(x) for x in c["names"]]
            C = {"제안": ensemble(cn, c["pred"], c["oof"], c["fold"], FINAL4, "pw_l1", zz, plat),
                 "같은 묶음 단순 평균": ensemble(cn, c["pred"], c["oof"], c["fold"], FINAL4, "avg", zz, plat),
                 "같은 묶음 하나 고르기": ensemble(cn, c["pred"], c["oof"], c["fold"], FINAL4, "sel1", zz, plat),
                 "제곱 오차 가중": ensemble(cn, c["pred"], c["oof"], c["fold"], FINAL4, "pw_l2", zz, plat),
                 "원고 제안(트리 3종)": ensemble(cn, c["pred"], c["oof"], c["fold"], T3, "pw_l2", zz, plat)}
            for b in ("xgb", "et", "gpr", "mlp"):
                C[b] = c["pred"][:, :, cn.index(b)]
            row2 = {k: float(seed_mape(v, y).mean()) for k, v in C.items()}
            cmp2 = {k: pair(C["제안"], C[k], y, groups) for k in ("같은 묶음 단순 평균", "같은 묶음 하나 고르기", "원고 제안(트리 3종)", best, "xgb")}
            o["confirm"] = {"explore": row1, "confirm": row2, "confirm_pairs": cmp2}
            for k in ("제안", "같은 묶음 단순 평균", "같은 묶음 하나 고르기", "제곱 오차 가중", "원고 제안(트리 3종)", "xgb", "et", "gpr", "mlp"):
                print(f"    {k:18s} 시드 0~9 {row1[k]:6.2f} | 시드 10~19 {row2[k]:6.2f}")
            for k, v in cmp2.items():
                print(f"    새 시드에서 제안 − {k}: {fmt_pair(v)}")
        else:
            o["confirm"] = {"explore": row1}
            print("    (새 시드 결과 파일 없음)")

        # ---- 2. 단계별 기여 · 하나씩 빼기
        base = load(f"preds_{tgt}.npz")
        ladder = []
        if base is not None and "xgb_log1p" in base.files:
            ladder.append(("선행 모델 [2]: XGB, log1p 목표값", float(np.mean([np.mean(np.abs(base["xgb_log1p"][s] - y) / y) * 100 for s in range(10)]))))
        ladder += [("XGB, 로그 목표값", row1["xgb"]), ("트리 3종 플랫폼별 가중(원고 제안)", row1["원고 제안(트리 3종)"]),
                   ("이종 4종 단순 평균", row1["같은 묶음 단순 평균"]), ("이종 4종 플랫폼별 가중(제곱 오차)", row1["제곱 오차 가중"]),
                   ("이종 4종 플랫폼별 가중(절대 오차) = 제안", row1["제안"])]
        drop = {}
        for b in FINAL4:
            rest = [x for x in FINAL4 if x != b]
            drop[b] = float(seed_mape(ensemble(names, pred, oof, fold, rest, "pw_l1", zz, plat), y).mean())
        o["ladder"], o["drop_one"] = ladder, drop
        print("[2] 단계별 MAPE(%)")
        for k, v in ladder:
            print(f"    {k:36s} {v:6.2f}")
        print("    묶음에서 하나씩 뺐을 때:", {f"-{b}": round(v, 2) for b, v in drop.items()}, f"(네 개 모두 {row1['제안']:.2f})")

        # ---- 3. 분해
        new, old, bs = M["제안"], M["원고 제안(트리 3종)"], M[best]
        ape_new = np.abs(np.exp(new) - y) / y * 100
        ape_old = np.abs(np.exp(old) - y) / y * 100
        ape_bs = np.abs(np.exp(bs) - y) / y * 100
        by_p = {PLAT_KO[p]: {"new": float(ape_new[:, plat == p].mean()), "old": float(ape_old[:, plat == p].mean()),
                             "best_single": float(ape_bs[:, plat == p].mean()),
                             **{b: float(seed_mape(M[b], y, plat == p).mean()) for b in FINAL4}} for p in plats}
        by_f = {FAM_KO[f]: {"n_cfg": int(len(set(groups[fam == f]))), "new": float(ape_new[:, fam == f].mean()),
                            "old": float(ape_old[:, fam == f].mean()), "best_single": float(ape_bs[:, fam == f].mean())} for f in fams}
        cells = {}
        for p in plats:
            for f in fams:
                m = (plat == p) & (fam == f)
                cells[f"{PLAT_KO[p]}×{FAM_KO[f]}"] = {"new": float(ape_new[:, m].mean()), "old": float(ape_old[:, m].mean())}
        improved = sum(v["new"] < v["old"] for v in cells.values())
        worse = sorted(((k, v["new"] - v["old"]) for k, v in cells.items() if v["new"] >= v["old"]), key=lambda kv: -kv[1])
        if tgt == "peak_mem":
            edges = np.quantile(y, [0, 1 / 3, 2 / 3, 1.0])
            labels = [f"{edges[i]:.0f}~{edges[i + 1]:.0f} MB" for i in range(3)]
        else:
            edges = np.array([0, 0.01, 0.1, 1.0, 10.0, 100.0, np.inf])
            labels = ["10 ms 미만", "10~100 ms", "0.1~1 s", "1~10 s", "10~100 s", "100 s 이상"]
        by_size = {}
        for i, lab in enumerate(labels):
            m = (y >= edges[i]) & (y < edges[i + 1]) if i < len(labels) - 1 else (y >= edges[i])
            if m.sum():
                by_size[lab] = {"n": int(m.sum()), "new": float(ape_new[:, m].mean()), "old": float(ape_old[:, m].mean()),
                                "best_single": float(ape_bs[:, m].mean())}
        tails = {k: {"within10": float((a <= 10).mean() * 100), "within20": float((a <= 20).mean() * 100),
                     "over50": float((a > 50).mean() * 100), "median": float(np.mean(np.median(a, axis=1))),
                     "p90": float(np.mean(np.percentile(a, 90, axis=1))), "max": float(np.mean(a.max(axis=1)))}
                 for k, a in (("new", ape_new), ("old", ape_old), ("best_single", ape_bs))}
        bias = {k: {"all": float((v - zz).mean() * 100), **{PLAT_KO[p]: float((v - zz)[:, plat == p].mean() * 100) for p in plats}}
                for k, v in (("new", new), ("old", old))}
        o["by_platform"], o["by_family"], o["cells"], o["by_size"], o["tails"], o["bias_pct"] = by_p, by_f, cells, by_size, tails, bias
        o["cells_improved"] = [improved, len(cells)]
        print(f"[3] 분해 — 제안 / 원고 제안 / 최고 단일({best})")
        print("    플랫폼:", {k: f"{v['new']:.1f}/{v['old']:.1f}/{v['best_single']:.1f}" for k, v in by_p.items()})
        print("    계열:", {k: f"{v['new']:.1f}/{v['old']:.1f}/{v['best_single']:.1f}" for k, v in by_f.items()})
        print("    크기:", {k: f"{v['new']:.1f}/{v['old']:.1f}/{v['best_single']:.1f} (n={v['n']})" for k, v in by_size.items()})
        print(f"    플랫폼×계열 {len(cells)}칸 중 원고 제안보다 낮아진 칸 {improved}개; 높아진 칸:", [(k, round(d, 1)) for k, d in worse[:6]])
        print("    오차 분포(±10% 이내/±20% 이내/50% 초과/중앙값/90백분위/최대):",
              {k: f"{v['within10']:.0f}/{v['within20']:.0f}/{v['over50']:.1f}/{v['median']:.1f}/{v['p90']:.0f}/{v['max']:.0f}" for k, v in tails.items()})
        print("    평균 치우침(%, 양수=과대 예측):", {k: {a: round(b, 1) for a, b in v.items()} for k, v in bias.items()})

        # ---- 4. 가장 크게 틀린 구성
        c_new = np.array([ape_new[:, groups == g].mean() for g in cfg])
        c_old = np.array([ape_old[:, groups == g].mean() for g in cfg])
        order = np.argsort(c_new)[::-1][:8]
        worst = [{"config": str(cfg[i]), "family": FAM_KO[str(fam[groups == cfg[i]][0])], "new": float(c_new[i]), "old": float(c_old[i])} for i in order]
        o["worst_configs"] = worst
        o["worst_family_counts"] = {}
        top16 = np.argsort(c_new)[::-1][:16]
        for i in top16:
            k = FAM_KO[str(fam[groups == cfg[i]][0])]
            o["worst_family_counts"][k] = o["worst_family_counts"].get(k, 0) + 1
        o["top10pct_share"] = float(np.sort(c_new)[::-1][:16].sum() / c_new.sum() * 100)
        print("[4] 가장 크게 틀린 구성(제안/원고 제안, %):", [(w["config"][:22], w["family"], round(w["new"]), round(w["old"])) for w in worst[:6]])
        print(f"    오차가 큰 상위 16개 구성의 계열: {o['worst_family_counts']} | 전체 오차 중 비중 {o['top10pct_share']:.0f}%")

        # ---- 5. 가중치
        wt = {PLAT_KO[p]: {b: {"mean": float(np.mean([w[j] for w in W_new[p]])), "sd": float(np.std([w[j] for w in W_new[p]], ddof=1))}
                           for j, b in enumerate(FINAL4)} for p in plats}
        wt_old = {PLAT_KO[p]: {b: {"mean": float(np.mean([w[j] for w in W_old[p]])), "sd": float(np.std([w[j] for w in W_old[p]], ddof=1))}
                               for j, b in enumerate(T3)} for p in plats}
        o["weights"], o["weights_paper"] = wt, wt_old
        print("[5] 제안의 플랫폼별 가중치(50폴드 평균±표준편차):")
        for p, v in wt.items():
            print(f"    {p:9s} " + "  ".join(f"{b} {x['mean']:.2f}±{x['sd']:.2f}" for b, x in v.items()))
        print("    가중치 표준편차 평균: 제안 %.2f | 원고 제안(트리 3종) %.2f" % (
            np.mean([x["sd"] for v in wt.values() for x in v.values()]), np.mean([x["sd"] for v in wt_old.values() for x in v.values()])))

        # ---- 6. 구성 재표집 신뢰구간
        def cfg_ape(pl):
            a = (np.abs(np.exp(pl) - y) / y * 100).mean(axis=0)
            return np.array([a[groups == g].mean() for g in cfg])
        cm = {k: cfg_ape(v) for k, v in M.items()}
        idx = rng.integers(0, len(cfg), size=(4000, len(cfg)))
        ci = {}
        bm = cm["제안"][idx].mean(axis=1)
        ci["제안 MAPE"] = [float(cm["제안"].mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
        for k in ("원고 제안(트리 3종)", "같은 묶음 단순 평균", "같은 묶음 하나 고르기", best):
            d = (cm["제안"] - cm[k])[idx].mean(axis=1)
            ci[f"제안 − {k}"] = [float((cm["제안"] - cm[k]).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        o["bootstrap_ci"] = ci
        o["pairs"] = {k: pair(M["제안"], M[k], y, groups) for k in ("원고 제안(트리 3종)", "같은 묶음 단순 평균", "같은 묶음 하나 고르기", "제곱 오차 가중", "공통 가중(절대 오차)", best, "xgb")}
        print("[6] 구성 158개를 다시 뽑아 구한 95% 구간(구성 평균 기준):")
        for k, v in ci.items():
            print(f"    {k:28s} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")
        for k, v in o["pairs"].items():
            print(f"    제안 − {k}: {fmt_pair(v)}")

        # ---- 7. 플랫폼 선택
        if tgt != "peak_mem":
            ix = {p: np.array([np.where((groups == g) & (plat == p))[0][0] for g in cfg]) for p in plats}
            Y = np.column_stack([y[ix[p]] for p in plats])
            dec = {}
            for k in ("제안", "원고 제안(트리 3종)", "xgb", best):
                acc, reg, rho = [], [], []
                det = {"MPS<ARM": [], "CUDA<x86": []}
                for s in range(S):
                    Q = np.column_stack([M[k][s][ix[p]] for p in plats])
                    b = Q.argmin(axis=1)
                    acc.append((b == Y.argmin(axis=1)).mean() * 100)
                    reg.append(np.mean(Y[np.arange(len(cfg)), b] / Y.min(axis=1) - 1) * 100)
                    rho.append(np.mean([spearmanr(Y[:, j], Q[:, j]).statistic for j in range(len(plats))]))
                    for key, (cpu, gpu) in (("MPS<ARM", ("Mac CPU", "MPS")), ("CUDA<x86", ("Desktop CPU", "CUDA"))):
                        ci_, gi_ = plats.index(cpu), plats.index(gpu)
                        det[key].append(float(((Q[:, gi_] > Q[:, ci_]) == (Y[:, gi_] > Y[:, ci_])).mean() * 100))
                dec[k] = {"fastest_acc": float(np.mean(acc)), "regret": float(np.mean(reg)), "rank_rho": float(np.mean(rho)),
                          "gpu_vs_cpu_acc": {a: float(np.mean(b_)) for a, b_ in det.items()}}
            o["decision"] = dec
            print("[7] 플랫폼 선택(가장 빠른 플랫폼 정답률 % / 손해 % / 구성 순위 상관 / GPU-CPU 우열 정답률):")
            for k, v in dec.items():
                print(f"    {k:18s} {v['fastest_acc']:.1f} / {v['regret']:.2f} / {v['rank_rho']:.3f} / {v['gpu_vs_cpu_acc']}")
        else:
            rho = {k: float(np.mean([np.mean([spearmanr(y[plat == p], np.exp(M[k][s][plat == p])).statistic for p in plats]) for s in range(S)])) for k in ("제안", "원고 제안(트리 3종)")}
            o["decision"] = {"rank_rho": rho}
            print("[7] 구성 순위 상관(메모리):", {k: round(v, 3) for k, v in rho.items()})

        # ---- 8. 새 계열 · 새 플랫폼
        lf = load(f"pool_lofo_{tgt}.npz")
        gen = {}
        if lf is not None:
            ln_ = [str(x) for x in lf["names"]]
            cols = [ln_.index(b) for b in FINAL4]
            tcols = [ln_.index(b) for b in T3]
            fam_tab = {}
            for f in fams:
                te = fam == f
                O = lf[f"oof_{f}"]
                tr = ~np.isnan(O[:, cols[0]])
                g = simplex_lad(O[tr][:, cols], zz[tr])
                W = {p: simplex_lad(O[tr & (plat == p)][:, cols], zz[tr & (plat == p)]) for p in plats}
                pn = np.sum(lf["pred"][te][:, cols] * np.array([W.get(p, g) for p in plat[te]]), axis=1)
                g3 = simplex_ls(O[tr][:, tcols], zz[tr])
                W3 = {p: simplex_ls(O[tr & (plat == p)][:, tcols], zz[tr & (plat == p)]) for p in plats}
                po = np.sum(lf["pred"][te][:, tcols] * np.array([W3.get(p, g3) for p in plat[te]]), axis=1)
                r2 = lambda q: float(1 - np.sum((q - zz[te]) ** 2) / np.sum((zz[te] - zz[te].mean()) ** 2))
                fam_tab[FAM_KO[f]] = {"new": mape(pn, y[te]), "new_r2": r2(pn), "old": mape(po, y[te]), "old_r2": r2(po),
                                      **{b: mape(lf["pred"][te][:, ln_.index(b)], y[te]) for b in FINAL4}}
            gen["lofo"] = fam_tab
            print("[8] 계열 제외 MAPE(%) — 제안 / 원고 제안 [xgb, et, gpr, mlp]:")
            for k, v in fam_tab.items():
                print(f"    {k:10s} {v['new']:7.1f} (ln R² {v['new_r2']:+.2f}) / {v['old']:7.1f} (ln R² {v['old_r2']:+.2f}) [" + ", ".join(f"{v[b]:.0f}" for b in FINAL4) + "]")
        lp = load(f"final_lopo_{tgt}.npz")
        if lp is not None:
            tab = {}
            for p in plats:
                te = plat == p
                O = lp["oof_" + p.replace(" ", "_")]
                tr = ~np.isnan(O[:, 0])
                pn = lp["pred"][te] @ simplex_lad(O[tr], zz[tr])
                tab[PLAT_KO[p]] = {"new": mape(pn, y[te]), **{b: mape(lp["pred"][te][:, j], y[te]) for j, b in enumerate(FINAL4)}}
            gen["lopo"] = tab
            print("    플랫폼 제외 MAPE(%) — 제안(공통 가중) [xgb, et, gpr, mlp]:", {k: f"{v['new']:.0f} [" + ", ".join(f"{v[b]:.0f}" for b in FINAL4) + "]" for k, v in tab.items()})
        o["generalization"] = gen

        # ---- 9. 데이터 양
        cv = load(f"final_curve_{tgt}.npz")
        if cv is not None:
            cur = {}
            Sc = cv["pred_25"].shape[0]
            for tag in ("25", "50", "75"):
                pl = ensemble(FINAL4, cv[f"pred_{tag}"], cv[f"oof_{tag}"], cv[f"fold_{tag}"], FINAL4, "pw_l1", zz, plat)
                cur[tag] = {"제안": float(seed_mape(pl, y).mean()), **{b: float(seed_mape(cv[f"pred_{tag}"][:, :, j], y).mean()) for j, b in enumerate(FINAL4)}}
            cur["100"] = {"제안": float(seed_mape(M["제안"][:Sc], y).mean()), **{b: float(seed_mape(M[b][:Sc], y).mean()) for b in FINAL4}}
            o["learning_curve"] = cur
            print(f"[9] 학습 구성 비율별 MAPE(%) (시드 {Sc}개): " + " | ".join(
                f"{t}%: 제안 {v['제안']:.1f}, xgb {v['xgb']:.1f}, et {v['et']:.1f}, gpr {v['gpr']:.1f}, mlp {v['mlp']:.1f}" for t, v in cur.items()))

        # ---- 10. 피처 로그 변환의 몫
        rw = load(f"final_rawfeat_{tgt}.npz")
        if rw is not None:
            Sr = rw["pred"].shape[0]
            raw = {b: {"log": float(seed_mape(pred[:Sr, :, names.index(b)], y).mean()), "raw": float(seed_mape(rw["pred"][:, :, j], y).mean())}
                   for j, b in enumerate(("gpr", "mlp", "svr"))}
            o["log_feature_effect"] = raw
            print("[10] 피처 로그 변환 유무(변환함 / 표준화만):", {b: f"{v['log']:.2f} / {v['raw']:.2f}" for b, v in raw.items()})

        # ---- 11. MLP 초기값 · GPR 불확실성
        mi = load(f"final_mlpinit_{tgt}.npz")
        if mi is not None:
            Sm = mi["pred"].shape[0]
            v0 = seed_mape(pred[:Sm, :, names.index("mlp")], y)
            v1, v2 = seed_mape(mi["pred"][:, :, 0], y), seed_mape(mi["pred"][:, :, 1], y)
            avg3 = (pred[:Sm, :, names.index("mlp")] + mi["pred"][:, :, 0] + mi["pred"][:, :, 1]) / 3
            o["mlp_init"] = {"init0": float(v0.mean()), "init1": float(v1.mean()), "init2": float(v2.mean()),
                             "sd_across_init": float(np.mean(np.std(np.column_stack([v0, v1, v2]), axis=1, ddof=1))),
                             "avg_of_3": float(seed_mape(avg3, y).mean())}
            print("[11] MLP 초기값 세 가지의 MAPE:", {k: round(v, 2) for k, v in o["mlp_init"].items()})
        gs = load(f"final_gprstd_{tgt}.npz")
        if gs is not None:
            err = np.abs(gs["mean"] - zz)
            rho = float(np.mean([spearmanr(gs["std"][s], err[s]).statistic for s in range(gs["std"].shape[0])]))
            cover = float((err <= 1.645 * gs["std"]).mean() * 100)
            ape = np.abs(np.exp(gs["mean"]) - y) / y * 100
            q = np.quantile(gs["std"], [1 / 3, 2 / 3])
            ter = {"low": float(ape[gs["std"] <= q[0]].mean()), "mid": float(ape[(gs["std"] > q[0]) & (gs["std"] <= q[1])].mean()),
                   "high": float(ape[gs["std"] > q[1]].mean())}
            top = gs["std"] >= np.quantile(gs["std"], 0.9)
            o["gpr_uncertainty"] = {"spearman_std_vs_abs_err": rho, "coverage_90": cover, "mape_by_std_tercile": ter,
                                    "mape_top10pct_std": float(ape[top].mean()), "mape_rest": float(ape[~top].mean())}
            print(f"     GPR 불확실성: 표준편차-오차 순위 상관 {rho:.2f} | 90% 구간 포함률 {cover:.0f}% | 불확실성 3분위별 MAPE {ter['low']:.1f}/{ter['mid']:.1f}/{ter['high']:.1f}"
                  f" | 불확실성 상위 10% {o['gpr_uncertainty']['mape_top10pct_std']:.1f} 대 나머지 {o['gpr_uncertainty']['mape_rest']:.1f}")

        # ---- 범위 안·밖(피처가 있을 때)
        if data is not None:
            from train_merged import NUMERIC
            d = data[tgt]
            lfx = np.log10(1.0 + d["X"][:, NUMERIC.index("flops")])
            inside = np.zeros((S, n), bool)
            for s in range(S):
                for f in range(5):
                    te = fold[s] == f
                    for fm in fams:
                        a, b = (~te) & (fam == fm), te & (fam == fm)
                        if b.any():
                            inside[s, b] = (lfx[b] >= lfx[a].min()) & (lfx[b] <= lfx[a].max())
            o["range"] = {"inside_share": float(inside.mean() * 100),
                          **{k: {"inside": float(a[inside].mean()), "outside": float(a[~inside].mean())} for k, a in (("new", ape_new), ("old", ape_old))}}
            print(f"[+] 학습 범위 안({o['range']['inside_share']:.0f}%)·밖 MAPE: 제안 {o['range']['new']['inside']:.1f}/{o['range']['new']['outside']:.1f} | 원고 제안 {o['range']['old']['inside']:.1f}/{o['range']['old']['outside']:.1f}")
        OUT[tgt] = o

    cost = os.path.join(RES, "smj_overhead_final.json")
    if os.path.exists(cost):
        OUT["cost"] = json.load(open(cost))
    path = os.path.join(RES, "smj_final_method.json")
    json.dump(OUT, open(path, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
