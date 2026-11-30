"""최종 구성 확정용 — 후보 구성을 탐색 시드(0~9)와 확인 시드(10~19)에서 나란히 비교한다(저장된 예측만 사용).

후보: 기반 모델 묶음(XGB 포함 여부, MLP를 초기값 3개 평균으로 바꾸는지, GPR 커널) × 가중 방식(공통·플랫폼별, 절대 오차 기준).
고르는 규칙(결과를 보기 전에 정함): 탐색 시드에서 세 대상 모두 가장 낮은 후보와 0.1%p 이내인 후보 가운데
모델 수가 가장 적고 가중치가 공통인 것을 고른다. 확인 시드는 고른 뒤의 확인에만 쓴다.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/select_final_config.py
산출: paper/smj/results/smj_final_select.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_diverse_pool import NAME, RES, TARGETS, cfg_err, mape  # noqa: E402
from analyze_final_method import ensemble, load, pair, seed_mape  # noqa: E402

CANDS = {
    "A  xgb+et+gpr+mlp · 플랫폼별": (["xgb", "et", "gpr", "mlp"], "pw_l1"),
    "C  xgb+et+gpr+mlp · 공통": (["xgb", "et", "gpr", "mlp"], "gw_l1"),
    "B  et+gpr+mlp · 플랫폼별": (["et", "gpr", "mlp"], "pw_l1"),
    "D  et+gpr+mlp · 공통": (["et", "gpr", "mlp"], "gw_l1"),
    "D3 et+gpr+mlp3 · 공통": (["et", "gpr", "mlp3"], "gw_l1"),
    "B3 et+gpr+mlp3 · 플랫폼별": (["et", "gpr", "mlp3"], "pw_l1"),
    "Dm et+gprM+mlp · 공통": (["et", "gpr_m52", "mlp"], "gw_l1"),
    "D3m et+gprM+mlp3 · 공통": (["et", "gpr_m52", "mlp3"], "gw_l1"),
    "E  et+gpr+gprM+mlp3 · 공통": (["et", "gpr", "gpr_m52", "mlp3"], "gw_l1"),
    "F  gpr+mlp3 · 공통": (["gpr", "mlp3"], "gw_l1"),
}
SINGLES = ["xgb", "et", "gpr", "gpr_m52", "mlp", "mlp3"]


def build(tgt):
    """탐색(0~9)·확인(10~19) 시드의 예측을 하나로 합치고 mlp3(초기값 3개 평균)을 만든다."""
    a, b, x = load(f"pool_{tgt}.npz"), load(f"poolconfirm_{tgt}.npz"), load(f"poolx_{tgt}.npz")
    an, bn, xn = [str(v) for v in a["names"]], [str(v) for v in b["names"]], [str(v) for v in x["names"]]
    base = ["xgb", "gb", "rf", "et", "gpr", "mlp"]
    pred = np.concatenate([a["pred"][:, :, [an.index(k) for k in base]], b["pred"][:, :, [bn.index(k) for k in base]]], axis=0)
    oof = np.concatenate([a["oof"][:, :, :, [an.index(k) for k in base]], b["oof"][:, :, :, [bn.index(k) for k in base]]], axis=0)
    fold = np.concatenate([a["fold"], b["fold"]], axis=0)
    assert np.array_equal(fold, x["fold"]), "추가 실행의 분할이 기존 실행과 다름"
    pred = np.concatenate([pred, x["pred"]], axis=2)
    oof = np.concatenate([oof, x["oof"]], axis=3)
    names = base + xn
    m = [names.index(k) for k in ("mlp", "mlp_i1", "mlp_i2")]
    pred = np.concatenate([pred, pred[:, :, m].mean(axis=2, keepdims=True)], axis=2)
    oof = np.concatenate([oof, oof[:, :, :, m].mean(axis=3, keepdims=True)], axis=3)
    names.append("mlp3")
    return names, a["y"], a["plat"], a["fam"], a["groups"], pred, oof, fold


def main():
    out = {}
    for tgt in TARGETS:
        names, y, plat, fam, groups, pred, oof, fold = build(tgt)
        zz = np.log(y)
        ex, cf = slice(0, 10), slice(10, 20)
        o = {"single": {}, "cand": {}}
        print(f"\n================ {NAME[tgt]} — 탐색 시드 / 확인 시드 MAPE(%) ================")
        S = {}
        for b in SINGLES:
            S[b] = pred[:, :, names.index(b)]
            o["single"][b] = [float(seed_mape(S[b][ex], y).mean()), float(seed_mape(S[b][cf], y).mean())]
            print(f"  단일 {b:8s} {o['single'][b][0]:6.2f} / {o['single'][b][1]:6.2f}")
        best_ex = min(SINGLES, key=lambda b: o["single"][b][0])
        paper = ensemble(names, pred, oof, fold, ["xgb", "gb", "rf"], "pw_l2", zz, plat)
        o["paper"] = [float(seed_mape(paper[ex], y).mean()), float(seed_mape(paper[cf], y).mean())]
        print(f"  원고 제안(트리 3종) {o['paper'][0]:6.2f} / {o['paper'][1]:6.2f} | 탐색 시드 최고 단일: {best_ex}")
        for cname, (members, mode) in CANDS.items():
            pl = ensemble(names, pred, oof, fold, members, mode, zz, plat)
            avg = ensemble(names, pred, oof, fold, members, "avg", zz, plat)
            sel = ensemble(names, pred, oof, fold, members, "sel1", zz, plat)
            row = {"explore": float(seed_mape(pl[ex], y).mean()), "confirm": float(seed_mape(pl[cf], y).mean()),
                   "n_models": len(members), "mode": mode}
            for tag, sl in (("explore", ex), ("confirm", cf)):
                row[f"vs_avg_{tag}"] = pair(pl[sl], avg[sl], y, groups)
                row[f"vs_sel_{tag}"] = pair(pl[sl], sel[sl], y, groups)
                row[f"vs_best_single_{tag}"] = pair(pl[sl], S[best_ex][sl], y, groups)
                row[f"vs_gpr_{tag}"] = pair(pl[sl], S["gpr"][sl], y, groups)
                row[f"vs_paper_{tag}"] = pair(pl[sl], paper[sl], y, groups)
            o["cand"][cname] = row
            v, w = row["vs_best_single_explore"], row["vs_best_single_confirm"]
            g, h = row["vs_gpr_explore"], row["vs_gpr_confirm"]
            print(f"  {cname:28s} {row['explore']:6.2f} / {row['confirm']:6.2f}"
                  f" | 최고 단일({best_ex}) 대비 {v['delta']:+.2f} ({v['wins']}/10, p={v['p']:.2g}) / {w['delta']:+.2f} ({w['wins']}/10, p={w['p']:.2g})"
                  f" | GPR 대비 {g['delta']:+.2f} (p={g['p']:.2g}) / {h['delta']:+.2f} (p={h['p']:.2g})"
                  f" | 평균 대비 {row['vs_avg_confirm']['delta']:+.2f} · 고르기 대비 {row['vs_sel_confirm']['delta']:+.2f} (확인)")
        o["best_single_explore"] = best_ex
        out[tgt] = o
    # ---- 규칙에 따른 선택(탐색 시드만 사용)
    ok = []
    for cname in CANDS:
        within = all(out[t]["cand"][cname]["explore"] <= min(v["explore"] for v in out[t]["cand"].values()) + 0.1 for t in TARGETS)
        if within:
            ok.append(cname)
    ok.sort(key=lambda c: (out[TARGETS[0]]["cand"][c]["n_models"], out[TARGETS[0]]["cand"][c]["mode"] != "gw_l1"))
    out["_rule"] = {"within_0.1_of_best_on_all_targets": ok, "chosen": ok[0] if ok else None}
    print("\n규칙(탐색 시드에서 세 대상 모두 최저와 0.1%p 이내) 통과:", ok, "→ 선택:", out["_rule"]["chosen"])
    json.dump(out, open(os.path.join(RES, "smj_final_select.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
