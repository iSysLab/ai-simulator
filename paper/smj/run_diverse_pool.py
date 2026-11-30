"""탐색 실험 — 기반 모델의 종류를 넓혀(트리 4종 + 플랫폼별 XGB + 선형 2종 + kNN + SVR + 신경망 + 가우시안 과정)
외부 폴드 예측과 내부 교차검증 예측을 저장한다. 결합 방법은 analyze_diverse_pool.py가 저장된 예측으로 비교한다.

절차는 run_smj_experiments.py와 같다: 외부 GroupKFold(5) × 내부 GroupKFold(4), 구성 단위, 시드마다 셔플, 타깃 ln y.
xgb·gb·rf는 원 실험과 같은 설정이라 예측이 원 실험과 일치해야 한다(--check로 확인).

사용(저장소 루트에서):
  .venv/bin/python -B paper/smj/run_diverse_pool.py --seeds 10 --jobs 8        # 본 실행(+ 계열 제외)
  .venv/bin/python -B paper/smj/run_diverse_pool.py --time-one-fold            # 한 폴드의 모델별 소요 시간만 재기
산출: paper/smj/results/pool_<타깃>.npz, pool_lofo_<타깃>.npz
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_smj_experiments import OUT_DIR, load_data  # noqa: E402
from train_merged import NUMERIC  # noqa: E402

NF = len(NUMERIC)                                   # 수치 피처 120개, 그 뒤에 플랫폼 원-핫을 붙여 쓴다
KEYS = ["flops", "total_params", "total_op_flops", "total_op_memory_read", "total_op_memory_write",
        "activation_memory_mb", "num_ops", "total_layers", "input_elements", "batch_size", "max_width", "num_mult_adds"]
KEY_IDX = [NUMERIC.index(k) for k in KEYS]
TARGETS = ["avg_train", "avg_infer", "peak_mem"]


class Raw(BaseEstimator, TransformerMixin):
    """수치 피처 120개만 넘긴다(트리 모델용 — 원 실험과 같은 입력)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, :NF]


class LogX(BaseEstimator, TransformerMixin):
    """수치 피처에 부호를 유지한 log1p를 적용한다(선형·거리·신경망 계열용)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        Z = X[:, :NF]
        return np.sign(Z) * np.log1p(np.abs(Z))


class LogLin(BaseEstimator, TransformerMixin):
    """플랫폼별 절편 + 연산량·메모리·크기 로그값 + 플랫폼별 기울기(로그-선형 모델용, 계열 정보는 쓰지 않음)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        P = X[:, NF:]
        K = np.log1p(np.abs(X[:, KEY_IDX]))
        return np.hstack([P, K] + [P[:, [j]] * K for j in range(P.shape[1])])


class PerPlatform(BaseEstimator, RegressorMixin):
    """플랫폼마다 따로 학습한 모델(플랫폼 간 정보를 공유하지 않는 모델)."""

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        lab = X[:, NF:].argmax(axis=1)
        self.models_ = {int(k): clone(self.base).fit(X[lab == k, :NF], y[lab == k]) for k in np.unique(lab)}
        self.fallback_ = clone(self.base).fit(X[:, :NF], y)
        return self

    def predict(self, X):
        lab = X[:, NF:].argmax(axis=1)
        out = np.zeros(len(X))
        for k in np.unique(lab):
            m = lab == k
            out[m] = self.models_.get(int(k), self.fallback_).predict(X[m, :NF])
        return out


def pipe(tr, model):
    return Pipeline([("tr", tr), ("sc", StandardScaler()), ("m", model)])


LEARNERS = {
    "xgb": (lambda: Pipeline([("tr", Raw()), ("m", XGBRegressor(learning_rate=0.1, random_state=42, n_jobs=1, verbosity=0))]),
            {"m__n_estimators": [200, 400], "m__max_depth": [3, 6]}),
    "gb": (lambda: Pipeline([("tr", Raw()), ("m", GradientBoostingRegressor(learning_rate=0.1, random_state=42))]),
           {"m__n_estimators": [200, 400], "m__max_depth": [3, 6]}),
    "rf": (lambda: Pipeline([("tr", Raw()), ("m", RandomForestRegressor(random_state=42, n_jobs=1))]),
           {"m__n_estimators": [100, 200], "m__max_depth": [None, 12]}),
    "et": (lambda: Pipeline([("tr", Raw()), ("m", ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=1))]),
           {"m__max_features": [1.0, 0.5], "m__min_samples_leaf": [1, 2]}),
    "xgb_pp": (lambda: PerPlatform(XGBRegressor(learning_rate=0.1, n_estimators=200, random_state=42, n_jobs=1, verbosity=0)),
               {"base__max_depth": [3, 6]}),
    "ridge": (lambda: pipe(LogX(), Ridge()), {"m__alpha": [0.1, 1.0, 10.0, 100.0]}),
    "loglin": (lambda: pipe(LogLin(), Ridge()), {"m__alpha": [0.01, 0.1, 1.0, 10.0]}),
    "knn": (lambda: pipe(LogX(), KNeighborsRegressor(weights="distance")), {"m__n_neighbors": [3, 5, 9]}),
    "svr": (lambda: pipe(LogX(), SVR(kernel="rbf", epsilon=0.05)), {"m__C": [10.0, 100.0], "m__gamma": ["scale", 0.003]}),
    "mlp": (lambda: pipe(LogX(), TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1500, tol=1e-5, random_state=0),
        transformer=StandardScaler())), {"m__regressor__alpha": [1e-3, 1e-1]}),
    "gpr": (lambda: pipe(LogX(), GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(0.05), normalize_y=True, random_state=0)),
        {"m__alpha": [1e-10]}),
}
NAMES = list(LEARNERS)   # 기본 실행에 쓰는 11종

# 추가 확인용 모델(기본 실행에는 넣지 않는다). 병렬 작업 프로세스가 이 모듈을 새로 읽어도 보이도록 여기에 둔다.
LEARNERS["gpr_raw"] = (lambda: pipe(Raw(), GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(0.05), normalize_y=True, random_state=0)),
    {"m__alpha": [1e-10]})                                   # 피처 로그 변환 없이 표준화만
LEARNERS["mlp_raw"] = (lambda: pipe(Raw(), TransformedTargetRegressor(
    regressor=MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1500, tol=1e-5, random_state=0),
    transformer=StandardScaler())), {"m__regressor__alpha": [1e-3, 1e-1]})
LEARNERS["svr_raw"] = (lambda: pipe(Raw(), SVR(kernel="rbf", epsilon=0.05)), {"m__C": [10.0, 100.0], "m__gamma": ["scale", 0.003]})
LEARNERS["gpr_m52"] = (lambda: pipe(LogX(), GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(0.05), normalize_y=True, random_state=0)),
    {"m__alpha": [1e-10]})                                   # 커널만 Matern 5/2로 바꾼 GPR
LEARNERS["et_log"] = (lambda: Pipeline([("tr", LogX()), ("m", ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=1))]),
                      {"m__max_features": [1.0, 0.5], "m__min_samples_leaf": [1, 2]})   # ExtraTrees는 분할 기준값을 범위 안에서 무작위로 뽑으므로 로그 변환의 영향을 받는다
LEARNERS["mlp_i1"] = (lambda: pipe(LogX(), TransformedTargetRegressor(
    regressor=MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1500, tol=1e-5, random_state=1),
    transformer=StandardScaler())), {"m__regressor__alpha": [1e-3, 1e-1]})   # MLP 초기값만 바꾼 것
LEARNERS["mlp_i2"] = (lambda: pipe(LogX(), TransformedTargetRegressor(
    regressor=MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1500, tol=1e-5, random_state=2),
    transformer=StandardScaler())), {"m__regressor__alpha": [1e-3, 1e-1]})


def augment(d):
    plats = sorted(set(d["plat"]))
    onehot = np.column_stack([(d["plat"] == p).astype(float) for p in plats])
    return np.hstack([d["X"], onehot])


def fit_pool(X, z, groups, cv, names=NAMES, timing=None):
    models, O = [], np.zeros((len(z), len(names)))
    for j, b in enumerate(names):
        t0 = time.perf_counter()
        mk, grid = LEARNERS[b]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gs = GridSearchCV(mk(), grid, cv=cv, scoring="r2", n_jobs=1).fit(X, z, groups=groups)
            O[:, j] = cross_val_predict(clone(gs.best_estimator_), X, z, cv=cv, groups=groups, n_jobs=1)
        models.append(gs.best_estimator_)
        if timing is not None:
            timing[b] = time.perf_counter() - t0
    return models, O


def run_seed(tgt, seed, d):
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    n, L = len(y), len(NAMES)
    pred = np.zeros((n, L))
    oof = np.full((5, n, L), np.nan)
    fold = np.zeros(n, int)
    for f, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)):
        inner = GroupKFold(4, shuffle=True, random_state=seed)
        models, O = fit_pool(X[tr], z[tr], groups[tr], inner)
        pred[te] = np.column_stack([m.predict(X[te]) for m in models])
        oof[f][tr] = O
        fold[te] = f
    return "cv", tgt, seed, pred, oof, fold


def run_lofo(tgt, family, d):
    X, y, groups = augment(d), d["y"], d["groups"]
    z = np.log(y)
    te = d["fam"] == family
    tr = ~te
    models, O = fit_pool(X[tr], z[tr], groups[tr], GroupKFold(4, shuffle=True, random_state=0))
    pred = np.full((len(y), len(NAMES)), np.nan)
    pred[te] = np.column_stack([m.predict(X[te]) for m in models])
    oof = np.full((len(y), len(NAMES)), np.nan)
    oof[tr] = O
    return "lofo", tgt, family, pred, oof, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--time-one-fold", action="store_true")
    ap.add_argument("--check", action="store_true", help="xgb·gb·rf의 시드 0 예측이 원 실험과 같은지 확인")
    ap.add_argument("--seed-start", type=int, default=0, help="첫 시드 번호(확인용 실행은 탐색에 쓰지 않은 시드로)")
    ap.add_argument("--learners", default="", help="쉼표로 구분한 기반 모델 이름(비우면 전체)")
    ap.add_argument("--tag", default="pool", help="산출 파일 이름 앞부분")
    ap.add_argument("--no-lofo", action="store_true")
    args = ap.parse_args()
    if args.learners:
        NAMES[:] = [b for b in args.learners.split(",") if b in LEARNERS]
    data = load_data()
    if args.time_one_fold:
        d = data["avg_train"]
        X, y, groups = augment(d), d["y"], d["groups"]
        tr, te = next(GroupKFold(5, shuffle=True, random_state=0).split(X, y, groups))
        timing = {}
        models, O = fit_pool(X[tr], np.log(y[tr]), groups[tr], GroupKFold(4, shuffle=True, random_state=0), timing=timing)
        P = np.column_stack([m.predict(X[te]) for m in models])
        ape = np.abs(np.exp(P) - y[te][:, None]) / y[te][:, None] * 100
        for j, b in enumerate(NAMES):
            print(f"  {b:7s} {timing[b]:6.1f} s | 이 폴드 MAPE {ape[:, j].mean():7.2f}%")
        print("  합계", round(sum(timing.values()), 1), "s")
        return
    t0 = time.time()
    tasks = [delayed(run_seed)(t, s, data[t]) for t in TARGETS for s in range(args.seed_start, args.seed_start + args.seeds)]
    if not args.no_lofo:
        tasks += [delayed(run_lofo)(t, f, data[t]) for t in TARGETS for f in sorted(set(data[t]["fam"]))]
    print("작업 수", len(tasks), flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    for tgt in TARGETS:
        d = data[tgt]
        runs = sorted([r for r in res if r[0] == "cv" and r[1] == tgt], key=lambda r: r[2])
        np.savez_compressed(os.path.join(OUT_DIR, f"{args.tag}_{tgt}.npz"), names=np.array(NAMES), y=d["y"], plat=d["plat"],
                            fam=d["fam"], groups=d["groups"], pred=np.array([r[3] for r in runs]),
                            oof=np.array([r[4] for r in runs]), fold=np.array([r[5] for r in runs]),
                            seeds=np.array([r[2] for r in runs]))
        if args.no_lofo:
            continue
        lofo = [r for r in res if r[0] == "lofo" and r[1] == tgt]
        pred = np.full((len(d["y"]), len(NAMES)), np.nan)
        oofs = {}
        for _, _, family, p, o, _ in lofo:
            m = d["fam"] == family
            pred[m] = p[m]
            oofs[family] = o
        np.savez_compressed(os.path.join(OUT_DIR, f"pool_lofo_{tgt}.npz"), names=np.array(NAMES), y=d["y"], plat=d["plat"],
                            fam=d["fam"], groups=d["groups"], pred=pred, **{f"oof_{k}": v for k, v in oofs.items()})
        if args.check:
            z = np.load(os.path.join(OUT_DIR, f"preds_{tgt}.npz"), allow_pickle=True)
            for b in ("xgb", "gb", "rf"):
                same = np.allclose(np.exp(runs[0][3][:, NAMES.index(b)]), z[b][0], rtol=1e-9)
                print(f"  확인 {tgt} {b}: 원 실험 시드 0 예측과 일치 {same}")
    print(f"저장 완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
