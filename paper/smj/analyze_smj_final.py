"""후속 실험의 결과 표와 수치 — run_smj_final.py가 저장한 예측으로 계산한다(재학습 없음). 스마트미디어저널 원고에는 넣지 않은 실험이다.

제안 모델: 기반 모델 ExtraTrees·GPR·MLP(초기값 3개 평균)의 로그 예측을 플랫폼별 가중치(0 이상, 합 1)로 결합한다.
           가중치는 바깥 학습 폴드의 내부 교차검증 예측에서 로그 절대 오차의 합이 가장 작도록 구한다(선형계획).
비교:      단일 모델, 단순 평균, 플랫폼별 모델 선택, 공통 가중, 제곱 오차 기준 가중, 원고의 모델(XGB·GB·RF 결합).

결과 표는 시드 0~9, 확인은 구성을 고르는 데 쓰지 않은 시드 10~19로 한다.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/analyze_smj_final.py [--tag smjfinal]
산출: paper/smj/results/smj_final_analysis.json
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "paper", "smj", "results")
TARGETS = ["avg_train", "avg_infer", "peak_mem"]
NAME = {"avg_train": "학습 시간", "avg_infer": "추론 시간", "peak_mem": "피크 메모리"}
PLATS = ["Desktop CPU", "CUDA", "Mac CPU", "MPS"]
PLAT_KO = {"Desktop CPU": "x86 CPU", "CUDA": "CUDA GPU", "Mac CPU": "ARM CPU", "MPS": "MPS"}
FAMS = ["simple_ann", "simple_cnn", "resnet_mnist", "mobilenet_mnist", "transformer", "gan"]
FAM_KO = {"simple_ann": "ANN", "simple_cnn": "CNN", "resnet_mnist": "ResNet", "mobilenet_mnist": "MobileNet",
          "transformer": "ViT", "gan": "GAN"}
MEMBERS = ["et", "gpr", "mlp"]                 # 제안 모델의 기반 모델
SINGLES = ["xgb", "et", "gpr", "mlp"]          # 표에 싣는 단일 모델
PROPOSED = "pw_l1"
MODE_KO = {"avg": "단순 평균", "psel_l2": "플랫폼별 모델 선택(제곱 오차)", "psel_l1": "플랫폼별 모델 선택(절대 오차)",
           "sel_l1": "모델 하나 선택(절대 오차)", "gw_l1": "공통 가중 결합", "pw_l2": "플랫폼별 가중 결합(제곱 오차)",
           "pw_l1": "(1) 플랫폼별 가중 결합 = 제안", "tree_l1": "(2) 결정 트리 기반 가중 결합", "meta": "(3) 메타 모델"}
COND_MODES = ("tree_l1", "meta")               # 조건 행렬이 필요한 결합 방법(원고의 방법 2·3)
GATE_GRID = [(d, m) for d in (1, 2, 3) for m in (40, 80, 120)]  # 결정 트리 깊이 × 잎 최소 샘플 수
GATE_SHRINK = 30                                                 # 잎의 가중치를 전체 가중치 쪽으로 당기는 강도(샘플 수 단위)
META_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]               # 메타 모델 릿지 정규화 강도


# ----------------------------------------------------------------------------- 가중치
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


def simplex_ls(O, z):
    """min Σ(z − O·w)², w ≥ 0, Σw = 1."""
    k = O.shape[1]
    if len(z) < k or k == 1:
        return np.full(k, 1.0 / k)
    res = minimize(lambda w: np.sum((z - O @ w) ** 2), np.full(k, 1.0 / k),
                   jac=lambda w: -2.0 * O.T @ (z - O @ w), method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}])
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def tree_gate(P, O, z, C_tr, C_te, groups_tr, seed, collect=None):
    """(방법 2) 얕은 회귀 트리가 조건으로 샘플을 나누고 잎마다 가중치를 구한다. run_smj_experiments.TreeGate와 같되
    잎의 가중치와 깊이 선택 기준을 절대 오차로 바꾼 것이다."""
    def fit_once(O, z, C, depth, min_leaf):
        err = np.abs(O - z[:, None])
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=0)
        tree.fit(C, err - err.mean(axis=1, keepdims=True))
        leaves, glob, W = tree.apply(C), simplex_lad(O, z), {}
        for lf in np.unique(leaves):
            m = leaves == lf
            W[int(lf)] = (m.sum() * simplex_lad(O[m], z[m]) + GATE_SHRINK * glob) / (m.sum() + GATE_SHRINK)
        return tree, W, glob

    def apply(model, P, C):
        tree, W, glob = model
        return np.sum(P * np.array([W.get(int(lf), glob) for lf in tree.apply(C)]), axis=1)

    best, best_err = None, np.inf
    for depth, min_leaf in GATE_GRID:
        e = sum(np.sum(np.abs(apply(fit_once(O[a], z[a], C_tr[a], depth, min_leaf), O[b], C_tr[b]) - z[b]))
                for a, b in GroupKFold(4, shuffle=True, random_state=seed).split(O, z, groups_tr))
        if e < best_err:
            best, best_err = (depth, min_leaf), e
    model = fit_once(O, z, C_tr, *best)
    if collect is not None:
        f = model[0].tree_.feature
        collect.setdefault("root", []).append(int(f[0]))
        collect.setdefault("used", []).append(sorted(set(int(v) for v in f if v >= 0)))
        collect.setdefault("params", []).append(best)
    return apply(model, P, C_te)


def meta_stack(P, O, z, C_tr, C_te, groups_tr, seed):
    """(방법 3) 세 예측의 평균을 기준으로 [평균과의 차이, 차이 × 조건]을 입력으로 잔차를 릿지 회귀로 학습한다(원 실험과 같음)."""
    def feats(Q, C):
        D = Q - Q.mean(axis=1, keepdims=True)
        return np.hstack([D] + [D * C[:, [k]] for k in range(C.shape[1])])
    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": META_ALPHAS},
                      cv=GroupKFold(4, shuffle=True, random_state=seed), scoring="neg_mean_squared_error", n_jobs=1)
    gs.fit(feats(O, C_tr), z - O.mean(axis=1), groups=groups_tr)
    return P.mean(axis=1) + gs.predict(feats(P, C_te))


def combine(P, O, z, plat_tr, plat_te, mode, collect=None, cond=None):
    """한 분할의 결합 예측. O·z: 학습 쪽 내부 교차검증 예측과 목표값(로그), P: 검증 쪽 기반 모델 예측(로그)."""
    if mode == "avg":
        return P.mean(axis=1)
    if mode == "tree_l1":
        return tree_gate(P, O, z, *cond, collect=collect)
    if mode == "meta":
        return meta_stack(P, O, z, *cond)
    kind, crit = mode.split("_")
    loss = (lambda A, b: np.mean(np.abs(A - b[:, None]), axis=0)) if crit == "l1" else (lambda A, b: np.mean((A - b[:, None]) ** 2, axis=0))
    fit = simplex_lad if crit == "l1" else simplex_ls
    if kind == "sel":
        return P[:, int(np.argmin(loss(O, z)))]
    if kind == "psel":
        g = int(np.argmin(loss(O, z)))
        pick = {p: int(np.argmin(loss(O[plat_tr == p], z[plat_tr == p]))) for p in np.unique(plat_tr)}
        if collect is not None:
            for p, k in pick.items():
                collect.setdefault(p, []).append(k)
        return P[np.arange(len(P)), np.array([pick.get(p, g) for p in plat_te])]
    g = fit(O, z)
    if kind == "gw":
        if collect is not None:
            collect.setdefault("_all", []).append(g)
        return P @ g
    W = {p: fit(O[plat_tr == p], z[plat_tr == p]) for p in np.unique(plat_tr)}
    if collect is not None:
        for p, w in W.items():
            collect.setdefault(p, []).append(w)
    return np.sum(P * np.array([W.get(p, g) for p in plat_te]), axis=1)


def run_method(D, members, mode, collect=None, key=""):
    """중첩 교차검증의 모든 시드에 대해 (시드, 샘플) 로그 예측을 만든다."""
    cols = [D["names"].index(b) for b in members]
    pred, oof, fold = D["pred" + key], D["oof" + key], D["fold" + key]
    out = np.zeros(pred.shape[:2])
    for s in range(pred.shape[0]):
        for f in np.unique(fold[s]):
            te = fold[s] == f
            O = oof[s, f][:, cols]
            tr = ~te & ~np.isnan(O[:, 0])
            cond = (D["C"][tr], D["C"][te], D["groups"][tr], int(D["seeds"][s])) if mode in COND_MODES else None
            out[s, te] = combine(pred[s][te][:, cols], O[tr], D["z"][tr], D["plat"][tr], D["plat"][te], mode, collect, cond)
    return out


# ----------------------------------------------------------------------------- 지표
def ape(pl, y):
    return np.abs(np.exp(pl) - y) / y * 100


def seed_mape(pl, y, m=None):
    a = ape(pl, y)
    return (a if m is None else a[:, m]).mean(axis=1)


def cfg_err(pl, y, groups):
    """구성별 |ln 오차|(시드·플랫폼 평균)."""
    e = np.abs(pl - np.log(y)).mean(axis=0)
    return np.array([e[groups == g].mean() for g in np.unique(groups)])


def pair(a, b, y, groups):
    """a − b: 시드 평균 MAPE 차이, a가 낮은 시드 수, a가 더 정확한 구성 수, 구성 단위 Wilcoxon p."""
    pa, pb = seed_mape(a, y), seed_mape(b, y)
    ca, cb = cfg_err(a, y, groups), cfg_err(b, y, groups)
    return {"delta": float((pa - pb).mean()), "wins": int((pa < pb).sum()), "n_seeds": int(len(pa)),
            "cfg_better": int((ca < cb).sum()), "n_cfg": int(len(ca)),
            "p": float(wilcoxon(ca, cb).pvalue) if np.any(ca != cb) else None}


def fp(v):
    return f"{v['delta']:+.2f}%p ({v['wins']}/{v['n_seeds']}회, 구성 {v['cfg_better']}/{v['n_cfg']}, p={v['p']:.2g})"


# ----------------------------------------------------------------------------- 입력
def add_mlp(names, arrs):
    """초기값이 다른 MLP 세 개의 예측 평균을 'mlp'라는 기반 모델로 덧붙인다(마지막 축이 학습기)."""
    idx = [names.index(k) for k in ("mlp_a", "mlp_b", "mlp_c")]
    return names + ["mlp"], [np.concatenate([a, a[..., idx].mean(axis=-1, keepdims=True)], axis=-1) for a in arrs]


def load(tag, kind, tgt):
    p = os.path.join(RES, f"{tag}_{kind}_{tgt}.npz")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def load_cv(tag, tgt):
    z = load(tag, "cv", tgt)
    names, (pred, oof) = add_mlp([str(v) for v in z["names"]], [z["pred"], z["oof"]])
    D = {"names": names, "y": z["y"], "z": np.log(z["y"]), "plat": z["plat"], "fam": z["fam"], "groups": z["groups"],
         "pred": pred, "oof": oof, "fold": z["fold"], "seeds": z["seeds"]}
    c = load(tag, "cond", tgt) or load("smjfinal", "cond", tgt)
    if c is not None:
        assert np.array_equal(c["groups"], D["groups"]) and np.array_equal(c["plat"], D["plat"])
        D["C"], D["C_names"] = c["C"], [str(v) for v in c["C_names"]]
    return D


def take(D, sl):
    return dict(D, pred=D["pred"][sl], oof=D["oof"][sl], fold=D["fold"][sl], seeds=D["seeds"][sl])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="smjfinal")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    OUT = {"_config": {"members": MEMBERS, "proposed": PROPOSED, "table_seeds": "0~9", "confirm_seeds": "10~19"}}
    for tgt in TARGETS:
        A = load_cv(args.tag, tgt)
        y, zz, plat, fam, groups = A["y"], A["z"], A["plat"], A["fam"], A["groups"]
        n = len(y)
        plats = [p for p in PLATS if p in set(plat)]
        cfg = np.unique(groups)
        E, C = take(A, slice(0, 10)), (take(A, slice(10, 20)) if A["pred"].shape[0] >= 20 else None)
        o = {"n": int(n)}
        print(f"\n\n################ {NAME[tgt]} (n={n}) ################")

        # ---- 원고의 실험(시드 0~9) — 같은 분할
        old = np.load(os.path.join(RES, f"preds_{tgt}.npz"), allow_pickle=True)
        assert np.array_equal(old["groups"], groups) and np.allclose(old["y"], y)
        OLD = {k: np.log(old[k]) for k in old.files if k not in ("y", "plat", "fam", "groups")}
        assert np.allclose(OLD["xgb"], E["pred"][:, :, E["names"].index("xgb")], rtol=1e-9), "XGB 예측이 원 실험과 다름"

        # ---- 방법별 예측
        W_pw, W_gw, picks, gate = {}, {}, {}, {}
        M = {b: E["pred"][:, :, E["names"].index(b)] for b in SINGLES + ["mlp_a"]}
        modes = [m for m in MODE_KO if m not in COND_MODES or "C" in A]
        for mode in modes:
            M[mode] = run_method(E, MEMBERS, mode, {"pw_l1": W_pw, "gw_l1": W_gw, "psel_l1": picks, "tree_l1": gate}.get(mode))
        M.update({"old_" + k: v for k, v in OLD.items()})
        best = min(SINGLES, key=lambda b: seed_mape(M[b], y).mean())
        new = M[PROPOSED]
        table4 = {k: float(seed_mape(v, y).mean()) for k, v in M.items()}
        o["table4"], o["best_single"] = table4, best
        print("[표 4] 방법별 MAPE(%), 시드 0~9")
        for k, lab in ([("old_xgb_log1p", "XGB(log1p 변환) [2]")] if "old_xgb_log1p" in M else []) + [
                ("xgb", "XGB"), ("old_gb", "GB(원고)"), ("old_rf", "RF(원고)"), ("et", "ExtraTrees"), ("gpr", "GPR"),
                ("mlp", "MLP(초기값 3개 평균)"), ("mlp_a", "MLP(초기값 1개)"), ("old_platform_w", "XGB·GB·RF 플랫폼별 가중(원고의 제안)"),
                ("old_average", "XGB·GB·RF 단순 평균(원고)")] + [(m, MODE_KO[m]) for m in modes]:
            print(f"    {lab:36s} {table4[k]:6.2f}")
        print(f"    가장 정확한 단일 모델: {best}")

        # ---- 그림·후속 분석용으로 바깥 폴드 예측을 원래 단위(초, MB)로 저장
        np.savez_compressed(os.path.join(RES, f"smjfinal_preds_{tgt}.npz"), y=y, plat=plat, fam=fam, groups=groups,
                            proposed=np.exp(new), average=np.exp(M["avg"]), global_w=np.exp(M["gw_l1"]),
                            select=np.exp(M["psel_l1"]), **{b: np.exp(M[b]) for b in SINGLES})

        # ---- 확인 시드
        if C is not None:
            Mc = {b: C["pred"][:, :, C["names"].index(b)] for b in SINGLES}
            for mode in modes:
                Mc[mode] = run_method(C, MEMBERS, mode)
            o["confirm"] = {"mape": {k: float(seed_mape(v, y).mean()) for k, v in Mc.items()},
                            "pairs": {k: pair(Mc[PROPOSED], Mc[k], y, groups) for k in Mc if k != PROPOSED}}
            print("[확인] 시드 10~19 MAPE:", {k: round(v, 2) for k, v in o["confirm"]["mape"].items()})
            for k in ["xgb", best, "avg", "psel_l2", "psel_l1", "gw_l1", "pw_l2"] + [m for m in COND_MODES if m in modes]:
                print(f"    제안 − {k}: {fp(o['confirm']['pairs'][k])}")

        # ---- 쌍대 비교(시드 0~9)
        o["pairs"] = {k: pair(new, M[k], y, groups) for k in M if k != PROPOSED}
        print("[쌍대 비교] 시드 0~9, 제안 − 비교 대상")
        for k in ["xgb", "et", "gpr", "mlp", "avg", "psel_l2", "psel_l1", "sel_l1", "gw_l1", "pw_l2"] + [m for m in COND_MODES if m in modes] + ["old_platform_w"]:
            print(f"    {k:16s} {fp(o['pairs'][k])}")

        # ---- 표 3: 플랫폼별
        t3 = {PLAT_KO[p]: {k: float(seed_mape(M[k], y, plat == p).mean()) for k in SINGLES + [PROPOSED, "avg", "gw_l1", "old_platform_w"]} for p in plats}
        o["table3"] = t3
        print("[표 3] 플랫폼별 MAPE(%): XGB / ExtraTrees / GPR / MLP / 제안 (원고의 제안)")
        gap = {k: [] for k in SINGLES + [PROPOSED, "avg"]}      # 조건(플랫폼)별 최고 단일 모델과의 차이
        for p, v in t3.items():
            bs = min(SINGLES, key=lambda b: v[b])
            for k in gap:
                gap[k].append(v[k] - v[bs])
            print(f"    {p:9s} {v['xgb']:6.2f} {v['et']:6.2f} {v['gpr']:6.2f} {v['mlp']:6.2f} | {v[PROPOSED]:6.2f}  ({v['old_platform_w']:.2f})"
                  f"  최고 단일 {bs} {v[bs]:.2f} → 제안과의 차 {v[PROPOSED] - v[bs]:+.2f}")
        o["gap_to_condition_best"] = {k: [float(x) for x in v] for k, v in gap.items()}

        # ---- 표 5: 가중치(바깥 학습 폴드 50개의 평균과 표준편차)
        wt = {PLAT_KO[p]: {b: {"mean": float(np.mean([w[j] for w in W_pw[p]])), "sd": float(np.std([w[j] for w in W_pw[p]], ddof=1))}
                           for j, b in enumerate(MEMBERS)} for p in plats}
        wt["공통"] = {b: {"mean": float(np.mean([w[j] for w in W_gw["_all"]])), "sd": float(np.std([w[j] for w in W_gw["_all"]], ddof=1))}
                    for j, b in enumerate(MEMBERS)}
        o["weights"] = wt
        o["psel_l1_picks"] = {PLAT_KO[p]: {MEMBERS[k]: int(np.sum(np.array(v) == k)) for k in range(len(MEMBERS))} for p, v in picks.items()}
        print("[표 5] 가중치 ExtraTrees / GPR / MLP (50개 폴드 평균 ± 표준편차)")
        for p, v in wt.items():
            print(f"    {p:9s} " + " / ".join(f"{v[b]['mean']:.2f}" for b in MEMBERS) + "   (± " + " / ".join(f"{v[b]['sd']:.2f}" for b in MEMBERS) + ")")
        print("    플랫폼별 모델 선택(절대 오차)이 고른 모델:", o["psel_l1_picks"])
        if gate:
            kind = lambda nm: "플랫폼" if nm.startswith("platform=") else "계열" if nm.startswith("family=") else "규모"
            cn = A["C_names"]
            root, used = {}, {}
            for r in gate["root"]:
                root[kind(cn[r])] = root.get(kind(cn[r]), 0) + 1
            for u in gate["used"]:
                for k in set(kind(cn[i]) for i in u):
                    used[k] = used.get(k, 0) + 1
            o["tree_gate"] = {"root_split": root, "folds_using": used, "n_folds": len(gate["root"]),
                              "root_features": {cn[r]: gate["root"].count(r) for r in sorted(set(gate["root"]))}}
            print(f"    결정 트리 기반 결합(50개 폴드): 첫 분할 조건 {root} | 분할에 쓴 폴드 수 {used} | 첫 분할 피처 {o['tree_gate']['root_features']}")

        # ---- 분해: 계열 · 크기 · 오차 분포
        a_new, a_old, a_best, a_xgb = ape(new, y), ape(M["old_platform_w"], y), ape(M[best], y), ape(M["xgb"], y)
        by_f = {FAM_KO[f]: {"n_cfg": int(len(set(groups[fam == f]))), "new": float(a_new[:, fam == f].mean()),
                            "best_single": float(a_best[:, fam == f].mean()), "xgb": float(a_xgb[:, fam == f].mean()),
                            "old": float(a_old[:, fam == f].mean()),
                            **{b: float(ape(M[b], y)[:, fam == f].mean()) for b in SINGLES}} for f in FAMS if f in set(fam)}
        o["by_family"] = by_f
        o["family_macro"] = {k: float(np.mean([v[k] for v in by_f.values()])) for k in ("new", "best_single", "xgb", "old")}
        o["family_new_lt_best"] = int(sum(v["new"] < v["best_single"] for v in by_f.values()))
        print(f"[계열] 제안 / 최고 단일({best}) / XGB / 원고의 제안:",
              {k: f"{v['new']:.1f}/{v['best_single']:.1f}/{v['xgb']:.1f}/{v['old']:.1f}" for k, v in by_f.items()})
        print(f"    계열 동일 비중 평균: {o['family_macro']} | 제안이 최고 단일보다 낮은 계열 {o['family_new_lt_best']}/{len(by_f)}")
        cuts = {"avg_train": [("1 s 미만", y < 1.0), ("1 s 이상", y >= 1.0)],
                "avg_infer": [("10 ms 미만", y < 0.01), ("10 ms 이상", y >= 0.01), ("100 ms 미만", y < 0.1), ("100 ms 이상", y >= 0.1)]}.get(tgt, [])
        o["by_size"] = {lab: {"n": int(m.sum()), "new": float(a_new[:, m].mean()), "best_single": float(a_best[:, m].mean()),
                              "xgb": float(a_xgb[:, m].mean()), "old": float(a_old[:, m].mean()),
                              **({"xgb_log1p": float(ape(M["old_xgb_log1p"], y)[:, m].mean())} if "old_xgb_log1p" in M else {})}
                        for lab, m in cuts}
        print("[크기] 제안/최고 단일/XGB/원고:", {k: f"{v['new']:.1f}/{v['best_single']:.1f}/{v['xgb']:.1f}/{v['old']:.1f} (n={v['n']})" for k, v in o["by_size"].items()})
        o["tails"] = {k: {"within10": float((a <= 10).mean() * 100), "within20": float((a <= 20).mean() * 100),
                          "over50": float((a > 50).mean() * 100), "median": float(np.mean(np.median(a, axis=1))),
                          "within20_seed0": float((a[0] <= 20).mean() * 100)}
                      for k, a in (("new", a_new), ("old", a_old), ("best_single", a_best), ("xgb", a_xgb))}
        print("[오차 분포] ±10% 이내/±20% 이내/50% 초과/중앙값/(시드 0의 ±20% 이내):",
              {k: f"{v['within10']:.0f}/{v['within20']:.0f}/{v['over50']:.1f}/{v['median']:.1f}/({v['within20_seed0']:.1f})" for k, v in o["tails"].items()})
        o["bias_pct"] = {k: float((v - zz).mean() * 100) for k, v in (("new", new), ("old", M["old_platform_w"]), ("xgb", M["xgb"]))}

        # ---- 결합할 여지: 오차 상관, 예측 범위 밖 비율, 사후 최적 가중
        def diag(P):                                            # P: (시드, 샘플, 모델) 로그 예측
            err = P - zz[None, :, None]
            corr = np.mean([np.corrcoef(err[s].T) for s in range(P.shape[0])], axis=0)
            outside = (zz[None, :] < P.min(axis=2)) | (zz[None, :] > P.max(axis=2))
            spread = (P.max(axis=2) - P.min(axis=2))
            return {"err_corr_mean": float(corr[np.triu_indices(P.shape[2], 1)].mean()),
                    "err_corr": [[float(v) for v in r] for r in corr],
                    "truth_outside_range_pct": float(outside.mean() * 100),
                    "median_spread_pct": float(np.median(np.expm1(spread)) * 100)}
        P_new = np.stack([M[b] for b in MEMBERS], axis=2)
        P_old = np.stack([OLD[b] for b in ("xgb", "gb", "rf")], axis=2)
        hind = np.zeros_like(new)
        hind_old = np.zeros_like(new)
        for s in range(new.shape[0]):
            for p in plats:
                m = plat == p
                hind[s, m] = P_new[s][m] @ simplex_lad(P_new[s][m], zz[m])
                hind_old[s, m] = P_old[s][m] @ simplex_lad(P_old[s][m], zz[m])
        o["room"] = {"new": {**diag(P_new), "avg": table4["avg"], "hindsight_pw": float(seed_mape(hind, y).mean()), "realized": table4[PROPOSED]},
                     "old": {**diag(P_old), "avg": table4["old_average"], "hindsight_pw": float(seed_mape(hind_old, y).mean()),
                             "realized": table4["old_platform_w"]}}
        for k, v in o["room"].items():
            print(f"[결합할 여지 · {'새 기반 모델' if k == 'new' else '원고(XGB·GB·RF)'}] 오차 상관 평균 {v['err_corr_mean']:.2f} | 실측값이 세 예측의 범위 밖 {v['truth_outside_range_pct']:.0f}%"
                  f" | 세 예측의 벌어짐(중앙값) {v['median_spread_pct']:.1f}% | 단순 평균 {v['avg']:.2f} → 사후 최적 가중 {v['hindsight_pw']:.2f} (실제 {v['realized']:.2f})")

        # ---- 구성 재표집 95% 구간
        def cfg_ape(pl):
            a = ape(pl, y).mean(axis=0)
            return np.array([a[groups == g].mean() for g in cfg])
        cm = {k: cfg_ape(M[k]) for k in ("xgb", best, "avg", "psel_l2", "gw_l1", "old_platform_w", PROPOSED)}
        idx = rng.integers(0, len(cfg), size=(4000, len(cfg)))
        ci = {"제안": [float(cm[PROPOSED].mean())] + [float(v) for v in np.percentile(cm[PROPOSED][idx].mean(axis=1), [2.5, 97.5])]}
        for k in cm:
            if k != PROPOSED:
                d = cm[PROPOSED] - cm[k]
                ci[f"제안 − {k}"] = [float(d.mean())] + [float(v) for v in np.percentile(d[idx].mean(axis=1), [2.5, 97.5])]
        o["bootstrap_ci"] = ci
        print("[구성 재표집 95% 구간]", {k: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in ci.items()})

        # ---- 가장 크게 틀린 구성
        c_new = cfg_ape(new)
        order = np.argsort(c_new)[::-1]
        o["worst_configs"] = [{"config": str(cfg[i]), "family": FAM_KO[str(fam[groups == cfg[i]][0])], "new": float(c_new[i]),
                               "old": float(cfg_ape(M["old_platform_w"])[i])} for i in order[:8]]
        cnt = {}
        for i in order[:16]:
            k = FAM_KO[str(fam[groups == cfg[i]][0])]
            cnt[k] = cnt.get(k, 0) + 1
        o["worst16_family_counts"], o["worst16_share"] = cnt, float(c_new[order[:16]].sum() / c_new.sum() * 100)
        print("[가장 크게 틀린 구성] 상위 16개의 계열:", cnt, f"| 전체 오차 중 {o['worst16_share']:.0f}% |",
              [(w["config"][:24], round(w["new"]), round(w["old"])) for w in o["worst_configs"][:5]])

        # ---- 학습 범위 안·밖: 검증 구성의 연산량(FLOPs)이 같은 계열 학습 구성의 범위 안에 있는가
        if "C" in A:
            lf = A["C"][:, A["C_names"].index("log_flops")]
            inside = np.zeros(new.shape, bool)
            for s in range(new.shape[0]):
                for f in np.unique(E["fold"][s]):
                    te = E["fold"][s] == f
                    for fm in np.unique(fam):
                        a, b = (~te) & (fam == fm), te & (fam == fm)
                        if b.any():
                            inside[s, b] = (lf[b] >= lf[a].min()) & (lf[b] <= lf[a].max())
            o["range"] = {"inside_share": float(inside.mean() * 100),
                          **{k: {"inside": float(a[inside].mean()), "outside": float(a[~inside].mean())}
                             for k, a in (("new", a_new), ("old", a_old), ("xgb", a_xgb), ("et", ape(M["et"], y)), ("gpr", ape(M["gpr"], y)))}}
            print(f"[학습 범위] 범위 안({o['range']['inside_share']:.0f}%)/밖 MAPE:",
                  {k: f"{v['inside']:.1f}/{v['outside']:.1f}" for k, v in o["range"].items() if k != "inside_share"})

        # ---- 플랫폼 선택
        if tgt != "peak_mem":
            ix = {p: np.array([np.where((groups == g) & (plat == p))[0][0] for g in cfg]) for p in plats}
            Y = np.column_stack([y[ix[p]] for p in plats])
            dec = {}
            for k in (PROPOSED, "xgb", best, "old_platform_w", "old_xgb_log1p"):
                acc, reg = [], []
                for s in range(new.shape[0]):
                    Q = np.column_stack([M[k][s][ix[p]] for p in plats])
                    b = Q.argmin(axis=1)
                    acc.append((b == Y.argmin(axis=1)).mean() * 100)
                    reg.append(np.mean(Y[np.arange(len(cfg)), b] / Y.min(axis=1) - 1) * 100)
                dec[k] = {"fastest_acc": float(np.mean(acc)), "regret": float(np.mean(reg))}
            o["decision"] = dec
            o["platform_spread_median"] = float(np.median(Y.max(axis=1) / Y.min(axis=1)))
            pairs_ = {}
            for key, (cpu, gpu) in (("MPS 대 ARM CPU", ("Mac CPU", "MPS")), ("CUDA GPU 대 x86 CPU", ("Desktop CPU", "CUDA"))):
                ci_, gi_ = plats.index(cpu), plats.index(gpu)
                slow = Y[:, gi_] > Y[:, ci_]                     # GPU가 같은 기기의 CPU보다 느린 구성
                agree, caught = [], []
                for s in range(new.shape[0]):
                    Q = np.column_stack([new[s][ix[p]] for p in plats])
                    q = Q[:, gi_] > Q[:, ci_]
                    agree.append((q == slow).mean() * 100)
                    caught.append(q[slow].mean() * 100 if slow.any() else np.nan)
                pairs_[key] = {"n_gpu_slower": int(slow.sum()), "agree_pct": float(np.mean(agree)), "gpu_slower_caught_pct": float(np.nanmean(caught))}
            o["gpu_vs_cpu"] = pairs_
            print("[플랫폼 선택] 가장 빠른 플랫폼 정답률 % / 손해 %:", {k: f"{v['fastest_acc']:.1f}/{v['regret']:.2f}" for k, v in dec.items()},
                  f"| 구성별 플랫폼 간 시간 차이(중앙값) {o['platform_spread_median']:.1f}배")
            print("    같은 기기에서 GPU가 CPU보다 느린 구성 수 / 우열을 맞힌 비율 / 느린 구성을 가려낸 비율:",
                  {k: f"{v['n_gpu_slower']} / {v['agree_pct']:.1f}% / {v['gpu_slower_caught_pct']:.1f}%" for k, v in pairs_.items()})
        o["rank_rho"] = {k: float(np.mean([np.mean([spearmanr(y[plat == p], M[k][s][plat == p]).statistic for p in plats]) for s in range(new.shape[0])]))
                         for k in (PROPOSED, "xgb")}

        # ---- 학습에 없던 계열 · 플랫폼
        gen = {}
        for kind, keys in (("lofo", [f for f in FAMS if f in set(fam)]), ("lopo", plats)):
            H = load(args.tag, kind, tgt)
            if H is None:
                continue
            names, (hp,) = add_mlp([str(v) for v in H["names"]], [H["pred"]])
            cols = [names.index(b) for b in MEMBERS]
            tab = {}
            for key in keys:
                te = (fam if kind == "lofo" else plat) == key
                _, (ho,) = add_mlp([str(v) for v in H["names"]], [H["oof_" + key.replace(" ", "_")]])
                tr = ~np.isnan(ho[:, cols[0]])
                pn = combine(hp[te][:, cols], ho[tr][:, cols], zz[tr], plat[tr], plat[te], PROPOSED)
                r2 = float(1 - np.sum((pn - zz[te]) ** 2) / np.sum((zz[te] - zz[te].mean()) ** 2))
                tab[(FAM_KO if kind == "lofo" else PLAT_KO)[key]] = {
                    "new": float(ape(pn, y[te]).mean()), "new_r2log": r2,
                    **{b: float(ape(hp[te][:, names.index(b)], y[te]).mean()) for b in SINGLES}}
            gen[kind] = tab
            print(f"[{'계열 제외' if kind == 'lofo' else '플랫폼 제외'}] MAPE(%) 제안 [XGB, ExtraTrees, GPR, MLP]:",
                  {k: f"{v['new']:.0f} [" + ", ".join(f"{v[b]:.0f}" for b in SINGLES) + "]" for k, v in tab.items()})
        o["generalization"] = gen

        # ---- 학습 구성 비율
        cv = load(args.tag, "curve", tgt)
        if cv is not None:
            cur = {}
            for tag in ("25", "50", "75"):
                names, (cp, co) = add_mlp([str(v) for v in cv["names"]], [cv[f"pred_{tag}"], cv[f"oof_{tag}"]])
                Dc = dict(A, names=names, pred=cp, oof=co, fold=cv[f"fold_{tag}"])
                pl = run_method(Dc, MEMBERS, PROPOSED)
                cur[tag] = {"new": float(seed_mape(pl, y).mean()), **{b: float(seed_mape(cp[:, :, names.index(b)], y).mean()) for b in SINGLES}}
            Sc = cv["pred_25"].shape[0]
            cur["100"] = {"new": float(seed_mape(new[:Sc], y).mean()), **{b: float(seed_mape(M[b][:Sc], y).mean()) for b in SINGLES}}
            o["learning_curve"] = cur
            print(f"[학습 구성 비율] (시드 {Sc}개) " + " | ".join(f"{t}%: 제안 {v['new']:.1f}, XGB {v['xgb']:.1f}, ET {v['et']:.1f}, GPR {v['gpr']:.1f}, MLP {v['mlp']:.1f}" for t, v in cur.items()))
        OUT[tgt] = o

    # ---- 10개 조건(예측 대상 × 플랫폼)에서 그 조건의 최고 단일 모델과의 차이
    gaps = {k: sum((OUT[t]["gap_to_condition_best"][k] for t in TARGETS), []) for k in SINGLES + [PROPOSED, "avg"]}
    OUT["condition_gap"] = {k: {"max": float(max(v)), "mean": float(np.mean(v)), "n_better": int(sum(x < 0 for x in v)), "n": len(v)} for k, v in gaps.items()}
    print("\n[10개 조건] 조건별 최고 단일 모델과의 차이(%p) — 최대 / 평균 / 더 낮은 조건 수:",
          {k: f"{v['max']:+.2f} / {v['mean']:+.2f} / {v['n_better']}" for k, v in OUT["condition_gap"].items()})

    cost = os.path.join(RES, "smj_cost_final.json")
    if os.path.exists(cost):
        OUT["cost"] = json.load(open(cost))
    path = os.path.join(RES, "smj_final_analysis.json")
    json.dump(OUT, open(path, "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
