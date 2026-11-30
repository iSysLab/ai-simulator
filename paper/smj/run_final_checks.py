"""제안 구성(XGB·ExtraTrees·GPR·MLP)을 여러 각도에서 확인하기 위한 추가 실행. 결과는 analyze_final_method.py가 읽는다.

  rawfeat  피처 로그 변환 없이(표준화만) GPR·MLP·SVR을 학습 — 로그 변환의 몫을 본다
  curve    학습 구성의 25·50·75%만 써서 네 모델을 학습 — 데이터 양에 따른 변화
  lopo     플랫폼 하나를 학습에서 빼고 그 플랫폼을 예측
  mlpinit  MLP의 초기값(난수)을 바꿔 다시 학습 — 초기값에 따른 흔들림
  gprstd   GPR이 내는 예측 불확실성(표준편차)을 함께 저장

절차·분할·설정은 run_diverse_pool.py와 같다(외부 5겹 × 내부 4겹, 구성 단위, 타깃 ln y).

사용(저장소 루트에서): .venv/bin/python -B paper/smj/run_final_checks.py [--seeds 5 --jobs 8 --only rawfeat,curve]
산출: paper/smj/results/final_<종류>_<타깃>.npz
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.svm import SVR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_diverse_pool as rp  # noqa: E402
from run_diverse_pool import LEARNERS, Raw, augment, fit_pool, pipe  # noqa: E402
from run_smj_experiments import OUT_DIR, load_data  # noqa: E402

TARGETS = ["avg_train", "avg_infer", "peak_mem"]
FINAL4 = ["xgb", "et", "gpr", "mlp"]
PLATS = ["Desktop CPU", "CUDA", "Mac CPU", "MPS"]

# gpr_raw·mlp_raw·svr_raw(피처 로그 변환 없음)와 mlp_i1·mlp_i2(초기값만 다름)는 run_diverse_pool.LEARNERS에 정의되어 있다.


def outer(X, y, groups, seed):
    return list(GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))


def run_simple(kind, tgt, seed, d, names):
    """names의 모델을 외부 5겹으로 학습해 검증 예측만 저장한다."""
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    pred = np.zeros((len(y), len(names)))
    for tr, te in outer(X, y, groups, seed):
        models, _ = fit_pool(X[tr], z[tr], groups[tr], GroupKFold(4, shuffle=True, random_state=seed), names=names)
        pred[te] = np.column_stack([m.predict(X[te]) for m in models])
    return kind, tgt, seed, {"pred": pred}


def run_curve(tgt, seed, d, frac):
    """외부 학습 폴드의 구성 중 frac만 무작위로 골라 학습한다(검증 폴드는 그대로)."""
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    n, L = len(y), len(FINAL4)
    pred, oof, fold = np.zeros((n, L)), np.full((5, n, L), np.nan), np.zeros(n, int)
    rng = np.random.default_rng(1000 + seed)
    for f, (tr, te) in enumerate(outer(X, y, groups, seed)):
        g = np.unique(groups[tr])
        keep = set(rng.choice(g, size=max(8, int(round(frac * len(g)))), replace=False))
        sub = tr[np.array([gg in keep for gg in groups[tr]])]
        models, O = fit_pool(X[sub], z[sub], groups[sub], GroupKFold(4, shuffle=True, random_state=seed), names=FINAL4)
        pred[te] = np.column_stack([m.predict(X[te]) for m in models])
        oof[f][sub] = O
        fold[te] = f
    return "curve", tgt, (seed, frac), {"pred": pred, "oof": oof, "fold": fold}


def run_lopo(tgt, plat_out, d):
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    te = d["plat"] == plat_out
    tr = ~te
    models, O = fit_pool(X[tr], z[tr], groups[tr], GroupKFold(4, shuffle=True, random_state=0), names=FINAL4)
    pred = np.full((len(y), len(FINAL4)), np.nan)
    pred[te] = np.column_stack([m.predict(X[te]) for m in models])
    oof = np.full((len(y), len(FINAL4)), np.nan)
    oof[tr] = O
    return "lopo", tgt, plat_out, {"pred": pred, "oof": oof}


def run_gprstd(tgt, seed, d):
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    mean, std = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in outer(X, y, groups, seed):
        mk, _ = LEARNERS["gpr"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = mk().fit(X[tr], z[tr])
        Xt = m[:-1].transform(X[te])
        mean[te], std[te] = m[-1].predict(Xt, return_std=True)
    return "gprstd", tgt, seed, {"mean": mean, "std": std}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="rawfeat,curve,lopo,mlpinit,gprstd")
    args = ap.parse_args()
    kinds = args.only.split(",")
    data = load_data()
    tasks = []
    for tgt in TARGETS:
        d = data[tgt]
        if "rawfeat" in kinds:
            tasks += [delayed(run_simple)("rawfeat", tgt, s, d, ["gpr_raw", "mlp_raw", "svr_raw"]) for s in range(args.seeds)]
        if "curve" in kinds:
            tasks += [delayed(run_curve)(tgt, s, d, fr) for s in range(args.seeds) for fr in (0.25, 0.5, 0.75)]
        if "lopo" in kinds:
            tasks += [delayed(run_lopo)(tgt, p, d) for p in PLATS if p in set(d["plat"])]
        if "mlpinit" in kinds and tgt != "peak_mem":
            tasks += [delayed(run_simple)("mlpinit", tgt, s, d, ["mlp_i1", "mlp_i2"]) for s in range(min(3, args.seeds))]
        if "gprstd" in kinds:
            tasks += [delayed(run_gprstd)(tgt, s, d) for s in range(args.seeds)]
    t0 = time.time()
    print("작업 수", len(tasks), flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    for tgt in TARGETS:
        d = data[tgt]
        base = dict(y=d["y"], plat=d["plat"], fam=d["fam"], groups=d["groups"])
        for kind in kinds:
            rs = [r for r in res if r[0] == kind and r[1] == tgt]
            if not rs:
                continue
            if kind in ("rawfeat", "mlpinit"):
                rs.sort(key=lambda r: r[2])
                np.savez_compressed(os.path.join(OUT_DIR, f"final_{kind}_{tgt}.npz"), seeds=np.array([r[2] for r in rs]),
                                    pred=np.array([r[3]["pred"] for r in rs]), **base)
            elif kind == "curve":
                out = {}
                for fr in (0.25, 0.5, 0.75):
                    sel = sorted([r for r in rs if r[2][1] == fr], key=lambda r: r[2][0])
                    tag = str(int(fr * 100))
                    out[f"pred_{tag}"] = np.array([r[3]["pred"] for r in sel])
                    out[f"oof_{tag}"] = np.array([r[3]["oof"] for r in sel])
                    out[f"fold_{tag}"] = np.array([r[3]["fold"] for r in sel])
                np.savez_compressed(os.path.join(OUT_DIR, f"final_curve_{tgt}.npz"), names=np.array(FINAL4), **out, **base)
            elif kind == "lopo":
                pred = np.full((len(d["y"]), len(FINAL4)), np.nan)
                oofs = {}
                for _, _, p, o in rs:
                    m = d["plat"] == p
                    pred[m] = o["pred"][m]
                    oofs["oof_" + p.replace(" ", "_")] = o["oof"]
                np.savez_compressed(os.path.join(OUT_DIR, f"final_lopo_{tgt}.npz"), names=np.array(FINAL4), pred=pred, **oofs, **base)
            elif kind == "gprstd":
                rs.sort(key=lambda r: r[2])
                np.savez_compressed(os.path.join(OUT_DIR, f"final_gprstd_{tgt}.npz"), mean=np.array([r[3]["mean"] for r in rs]),
                                    std=np.array([r[3]["std"] for r in rs]), **base)
    print(f"저장 완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
