"""후속 실험(스마트미디어저널 원고에는 넣지 않음) — 종류가 다른 기반 모델(ExtraTrees·GPR·MLP)의 예측을 플랫폼별 가중치로 결합한다.

기반 모델(모두 네 플랫폼을 함께 학습, 목표값 ln y):
  et      ExtraTrees. 입력은 수치 피처 120개 그대로(로그 변환을 적용해도 결합 결과의 차이가 0.03%p 이내였다).
  gpr     가우시안 과정 회귀(Matern 5/2 커널 + 잡음 항). 입력은 부호를 유지한 log1p 뒤 표준화.
  mlp_a·mlp_b·mlp_c   다층 퍼셉트론(128, 64). 초기값만 다른 세 개이며 분석에서 예측을 평균해 하나의 기반 모델로 쓴다.
  xgb     비교용 단일 모델(선행 연구의 모델). 결합에는 쓰지 않는다.
결합 가중치·모델 선택은 analyze_smj_final.py가 저장된 예측으로 계산한다(내부 교차검증 예측만 사용).

절차는 run_smj_experiments.py와 같다: 바깥 GroupKFold(5) × 내부 GroupKFold(4), 둘 다 구성(model_name) 단위, 시드마다 셔플.
바깥 검증 폴드는 하이퍼파라미터·가중치·재학습 어디에도 쓰지 않는다.

실행 종류(--only):
  cv     중첩 교차검증(시드 --seeds개, 기본 20: 0~9는 결과 표, 10~19는 구성을 고르는 데 쓰지 않은 확인용)
  lofo   계열 하나를 학습에서 빼고 그 계열을 예측
  lopo   플랫폼 하나를 학습에서 빼고 그 플랫폼을 예측
  curve  바깥 학습 폴드의 구성 중 25·50·75%만 써서 학습(시드 --curve-seeds개)
  cond   결합기가 보는 조건 행렬(플랫폼·계열 원-핫, 파라미터 수와 FLOPs의 로그)만 저장(학습 없음)

사용(저장소 루트에서):
  .venv/bin/python -B paper/smj/run_smj_final.py                       # 전체(8코어에서 약 25분)
  .venv/bin/python -B paper/smj/run_smj_final.py --seeds 1 --only cv   # 빠른 확인
산출: paper/smj/results/smjfinal_<종류>_<타깃>.npz
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_smj_experiments import OUT_DIR, load_data  # noqa: E402

TARGETS = ["avg_train", "avg_infer", "peak_mem"]
PLATS = ["Desktop CPU", "CUDA", "Mac CPU", "MPS"]
FRACS = (0.25, 0.5, 0.75)


class SignedLog(BaseEstimator, TransformerMixin):
    """부호를 유지한 log1p. 피처 값이 여러 자릿수에 걸쳐 있어 GPR·MLP 입력에 적용한다."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.sign(X) * np.log1p(np.abs(X))


def smooth(model):
    return Pipeline([("log", SignedLog()), ("sc", StandardScaler()), ("m", model)])


def mlp(init):
    return smooth(TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1500, tol=1e-5, random_state=init),
        transformer=StandardScaler()))


MLP_GRID = {"m__regressor__alpha": [1e-3, 1e-1]}
LEARNERS = {
    "xgb": (lambda: XGBRegressor(learning_rate=0.1, random_state=42, n_jobs=1, verbosity=0),
            {"n_estimators": [200, 400], "max_depth": [3, 6]}),
    "et": (lambda: ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=1),
           {"max_features": [1.0, 0.5], "min_samples_leaf": [1, 2]}),
    "gpr": (lambda: smooth(GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(0.05), normalize_y=True, random_state=0)),
        {}),                                          # 커널 매개변수는 주변 가능도로 정하므로 격자 탐색이 없다
    "mlp_a": (lambda: mlp(0), MLP_GRID),
    "mlp_b": (lambda: mlp(1), MLP_GRID),
    "mlp_c": (lambda: mlp(2), MLP_GRID),
}
BASE = list(LEARNERS)


def fit_base(X, z, groups, cv, timing=None, names=None):
    """학습기마다 내부 격자 탐색 → 최적 설정으로 전체 재학습한 모델과, 같은 내부 폴드의 교차검증 예측."""
    names = names or BASE
    models, O = [], np.zeros((len(z), len(names)))
    for j, b in enumerate(names):
        t0 = time.perf_counter()
        mk, grid = LEARNERS[b]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if grid:
                est = GridSearchCV(mk(), grid, cv=cv, scoring="r2", n_jobs=1).fit(X, z, groups=groups).best_estimator_
            else:
                est = mk().fit(X, z)
            O[:, j] = cross_val_predict(clone(est), X, z, cv=cv, groups=groups, n_jobs=1)
        models.append(est)
        if timing is not None:
            timing[b] = time.perf_counter() - t0
    return models, O


def predict_all(models, X):
    return np.column_stack([m.predict(X) for m in models])


def run_cv(tgt, seed, d, frac=None):
    """시드 하나의 중첩 교차검증. frac이 있으면 바깥 학습 폴드의 구성 중 그 비율만 무작위로 골라 학습한다."""
    X, y, groups = d["X"], d["y"], d["groups"]
    z = np.log(y)
    n, L = len(y), len(BASE)
    pred, oof, fold = np.zeros((n, L)), np.full((5, n, L), np.nan), np.zeros(n, int)
    rng = np.random.default_rng(1000 + seed)
    for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)):
        if frac is not None:
            g = np.unique(groups[tr])
            keep = set(rng.choice(g, size=max(8, int(round(frac * len(g)))), replace=False))
            tr = tr[np.array([gg in keep for gg in groups[tr]])]
        models, O = fit_base(X[tr], z[tr], groups[tr], GroupKFold(4, shuffle=True, random_state=seed))
        pred[te] = predict_all(models, X[te])
        oof[f][tr] = O
        fold[te] = f
    return ("cv" if frac is None else "curve"), tgt, (seed, frac), {"pred": pred, "oof": oof, "fold": fold}


def run_holdout(kind, tgt, key, d):
    """계열(lofo) 또는 플랫폼(lopo) 하나를 통째로 빼고 학습해 그 부분을 예측한다."""
    X, y, groups = d["X"], d["y"], d["groups"]
    z = np.log(y)
    te = (d["fam"] if kind == "lofo" else d["plat"]) == key
    tr = ~te
    models, O = fit_base(X[tr], z[tr], groups[tr], GroupKFold(4, shuffle=True, random_state=0))
    pred, oof = np.full((len(y), len(BASE)), np.nan), np.full((len(y), len(BASE)), np.nan)
    pred[te], oof[tr] = predict_all(models, X[te]), O
    return kind, tgt, key, {"pred": pred, "oof": oof}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--curve-seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="cv,lofo,lopo,curve,cond")
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--tag", default="smjfinal", help="산출 파일 이름 앞부분")
    args = ap.parse_args()
    kinds, targets = args.only.split(","), args.targets.split(",")
    data = load_data()
    tasks = []
    for tgt in targets:
        d = data[tgt]
        if "cv" in kinds:
            tasks += [delayed(run_cv)(tgt, s, d) for s in range(args.seeds)]
        if "curve" in kinds:
            tasks += [delayed(run_cv)(tgt, s, d, fr) for s in range(args.curve_seeds) for fr in FRACS]
        if "lofo" in kinds:
            tasks += [delayed(run_holdout)("lofo", tgt, f, d) for f in sorted(set(d["fam"]))]
        if "lopo" in kinds:
            tasks += [delayed(run_holdout)("lopo", tgt, p, d) for p in PLATS if p in set(d["plat"])]
    t0 = time.time()
    print("작업 수", len(tasks), flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    for tgt in targets:
        d = data[tgt]
        base = dict(names=np.array(BASE), y=d["y"], plat=d["plat"], fam=d["fam"], groups=d["groups"])
        path = lambda kind: os.path.join(OUT_DIR, f"{args.tag}_{kind}_{tgt}.npz")
        if "cond" in kinds:
            np.savez_compressed(path("cond"), C=d["C"], C_names=np.array(d["C_names"]), **base)
        rs = sorted([r for r in res if r[0] == "cv" and r[1] == tgt], key=lambda r: r[2][0])
        if rs:
            np.savez_compressed(path("cv"), seeds=np.array([r[2][0] for r in rs]), pred=np.array([r[3]["pred"] for r in rs]),
                                oof=np.array([r[3]["oof"] for r in rs]), fold=np.array([r[3]["fold"] for r in rs]), **base)
        rs = [r for r in res if r[0] == "curve" and r[1] == tgt]
        if rs:
            out = {}
            for fr in FRACS:
                sel = sorted([r for r in rs if r[2][1] == fr], key=lambda r: r[2][0])
                tag = str(int(fr * 100))
                out[f"pred_{tag}"] = np.array([r[3]["pred"] for r in sel])
                out[f"oof_{tag}"] = np.array([r[3]["oof"] for r in sel])
                out[f"fold_{tag}"] = np.array([r[3]["fold"] for r in sel])
            np.savez_compressed(path("curve"), **out, **base)
        for kind in ("lofo", "lopo"):
            rs = [r for r in res if r[0] == kind and r[1] == tgt]
            if not rs:
                continue
            pred, oofs = np.full((len(d["y"]), len(BASE)), np.nan), {}
            for _, _, key, o in rs:
                m = (d["fam"] if kind == "lofo" else d["plat"]) == key
                pred[m] = o["pred"][m]
                oofs["oof_" + key.replace(" ", "_")] = o["oof"]
            np.savez_compressed(path(kind), pred=pred, **oofs, **base)
    print(f"저장 완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
