"""후속 실험의 그림 1(예측 모델의 구조)과 그림 2(실측 시간 대 예측 시간). 스마트미디어저널 원고의 그림이 아니다.

그림 1은 설계로 정해지는 값만 쓴다. 그림 2는 analyze_smj_final.py가 저장한 제안 모델의 바깥 폴드 예측(시드 0)을 쓴다.
색은 장치 종류(CPU 파랑·GPU 주황), 마커는 기기(데스크톱 ●·맥북 ▲)로 구분해 흑백 인쇄에서도 읽을 수 있게 한다.

사용(저장소 루트에서): .venv/bin/python -B paper/smj/make_fig_smj_final.py [--seed 0]
산출: paper/smj/figures/fig1_smj_pipeline_rev.png, fig2_smj_scatter_rev.png
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
CPU, GPU = "#2a78d6", "#eb6834"
STYLE = {"Desktop CPU": ("x86 CPU", CPU, "o"), "CUDA": ("CUDA GPU", GPU, "o"),
         "Mac CPU": ("ARM CPU", CPU, "^"), "MPS": ("MPS", GPU, "^")}
PANELS = [("avg_train", "(a) 학습 시간"), ("avg_infer", "(b) 추론 시간")]
# 로그 눈금은 10^-2 대신 0.01처럼 소수로 쓴다(AppleGothic에 수식용 빼기 기호 U+2212가 없음)
PLAIN = mticker.FuncFormatter(lambda v, _: f"{v:g}")


def pipeline():
    fig, ax = plt.subplots(figsize=(3.4, 4.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 132)
    ax.axis("off")

    def box(x, y, w, h, text, fc="white", bold=False, fs=6.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec="black", lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2, style="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6, lw=0.6, color="black", linestyle=style))

    box(8, 120, 84, 10, "6개 모델 계열 · 158개 구성\n(ANN · CNN · ResNet · MobileNet · ViT · GAN)")
    box(2, 96, 46, 16, "실측 (4개 하드웨어 플랫폼)\n학습·추론 시간 632개\nGPU 피크 메모리 316개", fc="0.92")
    box(52, 96, 46, 16, "ONNX 변환\n(opset 17)\n프레임워크 중립 그래프")
    arrow(38, 120, 25, 112.6)
    arrow(62, 120, 75, 112.6)
    box(2, 76, 46, 13, "하드웨어 정보 자동 수집\n(하드웨어 36열)", fc="0.92")
    box(52, 76, 46, 13, "구조·op-level 피처 추출\n(shape inference)")
    arrow(25, 96, 25, 89.6)
    arrow(75, 96, 75, 89.6)
    box(22, 59, 56, 10, "130열 피처 스키마 (수치 입력 120개)", bold=True)
    arrow(25, 76, 40, 69.6)
    arrow(75, 76, 60, 69.6)
    # 기반 모델 세 개(바깥 상자 안에 나란히)
    ax.add_patch(FancyBboxPatch((6, 33), 90, 20, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec="black", lw=0.6))
    ax.text(51, 50.2, "기반 모델 (목표값: ln y, 4개 플랫폼 공통 학습)", ha="center", va="center", fontsize=6.0)
    for x, name in ((9, "ExtraTrees\n(원래 피처)"), (38, "GPR\n(로그 변환 피처)"), (67, "MLP\n(로그 변환 피처)")):
        box(x, 35, 26, 11.5, name, fc="0.92", fs=5.8)
    arrow(50, 59, 50, 53.6)
    # 실측 목표값 → 기반 모델 (점선)
    ax.plot([3, 3], [96, 43.5], color="black", lw=0.6, ls=":")
    arrow(3, 43.5, 5.4, 43.5, style=":")
    ax.text(4.1, 70, "목표값", fontsize=5.4, rotation=90, ha="left", va="center", style="italic")
    box(7, 17, 86, 11.5, "플랫폼별 가중 결합\n교차검증 예측의 절대 오차가 가장 작도록\n플랫폼마다 결합 가중치 학습", fs=5.8)
    for x0, x1 in ((22, 38), (51, 50), (80, 62)):
        arrow(x0, 34.6, x1, 29.1)
    box(14, 1, 72, 10, "예측: 학습 시간 · 추론 시간 · 피크 메모리", bold=True)
    arrow(50, 17, 50, 11.6)
    out = os.path.join(FIG, "fig1_smj_pipeline_rev.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("saved", out)


def scatter(seed):
    # 원고에 단 폭(79 mm)으로 넣으므로 그림 크기를 그 폭에 맞추고, 글씨는 7 pt 안팎으로 둔다(축소되지 않음)
    fig, axes = plt.subplots(1, 2, figsize=(3.1, 1.72), dpi=300)
    for ax, (tgt, title) in zip(axes, PANELS):
        d = np.load(os.path.join(RES, f"smjfinal_preds_{tgt}.npz"), allow_pickle=True)
        y, p, plat = d["y"], d["proposed"][seed], d["plat"]
        within = float((np.abs(p - y) / y <= 0.2).mean() * 100)
        print(f"{tgt}: 시드 {seed}에서 ±20% 이내 {within:.1f}%")
        lo, hi = 10 ** np.floor(np.log10(min(y.min(), p.min()))), 10 ** np.ceil(np.log10(max(y.max(), p.max())))
        line = np.array([lo, hi])
        ax.plot(line, line, color="#0b0b0b", lw=0.6, zorder=1)
        for f in (0.8, 1.2):
            ax.plot(line, line * f, color="#8a8984", lw=0.5, ls="--", zorder=1)
        for key, (label, color, marker) in STYLE.items():
            m = plat == key
            ax.scatter(y[m], p[m], s=6, c=color, marker=marker, linewidths=0.2, edgecolors="white", alpha=0.85, label=label, zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            # 5자리 범위라 눈금 글씨는 두 자리(100배)마다, 10배 눈금은 짧은 눈금으로만 둔다
            axis.set_major_locator(mticker.LogLocator(base=100))
            axis.set_minor_locator(mticker.LogLocator(base=10))
            axis.set_major_formatter(PLAIN)
            axis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.set_xlabel("실측 (초)", fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6.5, length=2.5, width=0.4, pad=1)
        ax.tick_params(which="minor", length=1.5, width=0.3)
        for s in ax.spines.values():
            s.set_linewidth(0.4)
            s.set_color("#52514e")
    axes[0].set_ylabel("예측 (초)", fontsize=7, labelpad=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, frameon=False,
               handletextpad=0.2, columnspacing=0.8, markerscale=1.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.09, 1, 1))
    out = os.path.join(FIG, "fig2_smj_scatter_rev.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    pipeline()
    scatter(args.seed)
