"""방어 맞바꿈 그래프: 가로 = 말 알아듣기(ESTOI, 타이핑 구간), 세로 = 공격 정확도.

왼쪽은 방어를 모르는 공격자(naive), 오른쪽은 방어를 알고 다시 학습한 공격자(adaptive).
점선: 찍어서 맞히는 확률(1/36), 공개 데이터 배경 누설 바닥(배경 50ms만으로 맞힌 비율).

    .venv/bin/python -I src/plot_tradeoff.py results/tradeoff_attack_zoom.json results/tradeoff_speech.json results/tradeoff.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for name in ["Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Malgun Gothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def main():
    atk = json.loads(Path(sys.argv[1]).read_text())
    sp = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3])
    floor = None
    bg = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(sys.argv[1]).parent / "zoom_bgonly_cv.json"
    source = sys.argv[5] if len(sys.argv) > 5 else "맥북 키 소리(공개 데이터 줌 녹음)"
    if bg.exists():
        floor = json.loads(bg.read_text())["top1"]
    A = {r["cond"]: r for r in atk["rows"]}
    S = {r["cond"]: r for r in sp["rows"]}
    conds = [c for c in A if c in S]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, facecolor=SURFACE)
    for ax, key, title in [(axes[0], "naive_top1", "방어를 모르는 공격자"), (axes[1], "adaptive_top1", "방어를 알고 다시 학습한 공격자")]:
        ax.set_facecolor(SURFACE)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=10)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axhline(atk["chance"] * 100, color=TEXT2, lw=1, ls=(0, (4, 3)))
        if floor is not None and key == "adaptive_top1":
            ax.axhline(floor * 100, color=TEXT2, lw=1, ls=(0, (1, 2)))
            ax.text(1.0, floor * 100 + 1.2, f"배경만으로 맞힘 {floor * 100:.0f}%", color=TEXT2, fontsize=9, ha="right")

        right = key == "adaptive_top1"

        def series(prefix, color, label, show, offs):
            cs = sorted([c for c in conds if c.startswith(prefix)], key=lambda c: int(c.split(":")[1]))
            xs = [S[c]["estoi"] for c in cs]
            ys = [A[c][key] * 100 for c in cs]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=label, zorder=3)
            for c, x, y_ in zip(cs, xs, ys):
                L = c.split(":")[1]
                if L in show:
                    ax.annotate(f"{L}ms", (x, y_), textcoords="offset points", xytext=offs.get(L, (6, 5)),
                                fontsize=9, color=TEXT, ha="left")

        if right:
            series("holes", BLUE, "누름·뗌 짧은 구멍 두 개 (키마다 각 L ms)", {"20", "40", "60", "80", "120"},
                   {"20": (-34, -4), "40": (8, -2), "60": (8, -2), "80": (6, -16), "120": (-40, -3)})
            series("long", ORANGE, "누름부터 긴 구멍 하나 (뗀 시각 모를 때)", {"150", "300"}, {"150": (-46, 8), "300": (8, -4)})
        else:
            series("holes", BLUE, "누름·뗌 짧은 구멍 두 개 (키마다 각 L ms)", {"20", "40", "60"}, {"20": (8, -2), "40": (8, 2), "60": (8, -12)})
            series("long", ORANGE, "누름부터 긴 구멍 하나 (뗀 시각 모를 때)", set(), {})
        ref_off = {"none": (10, -4), "deepfilter": (0, 22) if not right else (0, 16), "burst": (8, 26) if not right else (10, 16)}
        ref_ha = {"none": "left", "deepfilter": "center", "burst": "left"}
        for c, lab in [("none", "방어 없음"), ("deepfilter", "신경망 잡음 제거 (DeepFilterNet)"), ("burst", "타이핑 동안 통째로 (말 없을 때 모드)")]:
            if c in A and c in S:
                x, y_ = S[c]["estoi"], A[c][key] * 100
                ax.plot([x], [y_], marker="D", ms=8, color=AQUA, mec=SURFACE, mew=2, ls="none", zorder=4,
                        label="비교 기준점" if c == "none" else None)
                ax.annotate(lab, (x, y_), textcoords="offset points", xytext=ref_off[c], fontsize=9, color=TEXT,
                            ha=ref_ha[c], va="center")
        ax.set_title(title, color=TEXT, fontsize=12, loc="left")
        ax.set_xlabel("말 알아듣기 (ESTOI, 타이핑 구간, 1 = 원래 말 그대로)", color=TEXT2, fontsize=10)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-2, 105)
    axes[0].set_ylabel("공격이 키를 맞힌 비율 (%)", color=TEXT2, fontsize=10)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=TEXT)
    fig.suptitle("지울수록 공격은 막히고 말은 끊긴다", color=TEXT, fontsize=14, x=0.06, ha="left")
    fig.text(0.06, 0.905, f"{source} · 말소리 {sp['n_utts']}개에 키 10타(초당 약 4타, 키 소리 +6dB) · 구멍은 잡음으로 채움 · 회색 파선 = 찍어서 맞힘 2.8%",
             color=TEXT2, fontsize=9, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    # 그림과 같은 숫자를 표로도 남긴다(색만으로 읽지 않게)
    rows = ["방어,키당 지운 ms,구간 중 지운 비율,ESTOI,naive %,adaptive %"]
    for c in conds:
        rows.append(f"{c},{A[c]['muted_ms']},{S[c]['muted_frac']:.2f},{S[c]['estoi']:.3f},"
                    f"{A[c]['naive_top1'] * 100:.1f},{A[c]['adaptive_top1'] * 100:.1f}")
    out.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    print(out, out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
