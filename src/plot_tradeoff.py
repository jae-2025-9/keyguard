"""방어 맞바꿈 그래프: 가로 = 말 알아듣기(ESTOI, 타이핑 구간), 세로 = 방어를 알고 다시 학습한 공격자의 키 맞힘 비율.

방어를 모르는 공격자의 범위는 부제에 숫자로 적는다(모든 방어에서 바닥 근처라 따로 그리면 점이 겹친다).
같은 숫자를 표(.csv)로도 남긴다.

    .venv/bin/python -I src/plot_tradeoff.py 공격.json 말소리.json 그림.png [배경만.json] [데이터 설명]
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

# 점 라벨 위치: (글자 위치 오프셋 pt, 정렬) 또는 ("arrow", 데이터 좌표 x, y, 정렬)
LABELS = {
    "holes:20": ((-10, 0), "right"), "holes:40": ((10, -2), "left"), "holes:60": ((10, -2), "left"),
    "holes:80": ((0, -18), "center"), "holes:120": ((6, -16), "left"),
    "long:150": ((0, 10), "center"), "long:300": ("arrow", 0.015, 16, "left"),
    "none": ((10, -2), "left"), "deepfilter": ((0, 14), "center"), "burst": ("arrow", 0.12, 26, "left"),
}
NAMES = {"none": "방어 없음", "deepfilter": "신경망 잡음 제거 (DeepFilterNet)", "burst": "타이핑 동안 통째로 (말 없을 때 모드)",
         "long:300": "긴 구멍 300ms"}


def label(ax, c, x, y, text):
    spec = LABELS.get(c)
    if spec is None:
        return
    if spec[0] == "arrow":
        _, tx, ty, ha = spec
        ax.annotate(text, (x, y), xytext=(tx, ty), textcoords="data", fontsize=10, color=TEXT, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8, shrinkA=2, shrinkB=5))
    else:
        off, ha = spec
        ax.annotate(text, (x, y), textcoords="offset points", xytext=off, fontsize=10, color=TEXT, ha=ha, va="center")


def main():
    atk = json.loads(Path(sys.argv[1]).read_text())
    sp = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3])
    bg = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    source = sys.argv[5] if len(sys.argv) > 5 else "맥북 키 소리"
    titled = not (len(sys.argv) > 6 and sys.argv[6] == "notitle")  # 발표자료용은 슬라이드 제목과 겹치지 않게 뺀다
    floor = json.loads(bg.read_text())["top1"] if bg and bg.exists() else None
    A = {r["cond"]: r for r in atk["rows"]}
    S = {r["cond"]: r for r in sp["rows"]}
    conds = [c for c in A if c in S]
    naive = [A[c]["naive_top1"] * 100 for c in conds if c != "none"]

    fig, ax = plt.subplots(figsize=(12, 6.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=11)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(atk["chance"] * 100, color=TEXT2, lw=1, ls=(0, (4, 3)))
    ax.text(1.0, atk["chance"] * 100 - 0.8, "찍어서 맞힘 2.8%", color=TEXT2, fontsize=10, ha="right", va="top")
    if floor is not None:
        ax.axhline(floor * 100, color=TEXT2, lw=1, ls=(0, (1, 2)))
        ax.text(1.0, floor * 100 + 1.2, f"키 소리 없이 배경만으로 {floor * 100:.0f}%", color=TEXT2, fontsize=10, ha="right")

    for prefix, color, name in [("holes", BLUE, "누름·뗌 짧은 구멍 두 개 (키마다 각 L ms)"), ("long", ORANGE, "누름부터 긴 구멍 하나 (뗀 시각 모를 때)")]:
        cs = sorted([c for c in conds if c.startswith(prefix)], key=lambda c: int(c.split(":")[1]))
        xs, ys = [S[c]["estoi"] for c in cs], [A[c]["adaptive_top1"] * 100 for c in cs]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=9, mec=SURFACE, mew=2, label=name, zorder=3)
        for c, x, y in zip(cs, xs, ys):
            label(ax, c, x, y, NAMES.get(c, f"{c.split(':')[1]}ms"))
    first = True
    for c in ["none", "deepfilter", "burst"]:
        if c in A and c in S:
            x, y = S[c]["estoi"], A[c]["adaptive_top1"] * 100
            ax.plot([x], [y], marker="D", ms=9, color=AQUA, mec=SURFACE, mew=2, ls="none", zorder=4, label="비교 기준점" if first else None)
            first = False
            label(ax, c, x, y, NAMES[c])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-4, 100)
    ax.set_xlabel("말 알아듣기 (ESTOI, 초당 약 4타로 친 구간, 1 = 원래 말 그대로)", color=TEXT2, fontsize=11)
    ax.set_ylabel("방어를 알고 다시 학습한 공격자가 키를 맞힌 비율 (%)", color=TEXT2, fontsize=11)
    if titled:
        fig.suptitle("지울수록 공격은 막히고 말은 끊긴다", color=TEXT, fontsize=16, x=0.07, ha="left", y=0.97)
    fig.text(0.07, 0.885 if titled else 0.95, f"{source} · 말소리 {sp['n_utts']}개에 키 10타 섞음 · 구멍은 잡음으로 채움 · "
             f"방어를 모르는 공격자는 모든 방어에서 {min(naive):.1f}~{max(naive):.1f}%", color=TEXT2, fontsize=10, ha="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88 if titled else 0.94))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    rows = ["방어,키당 지운 ms,구간 중 지운 비율,ESTOI,naive %,adaptive %"]
    for c in conds:
        rows.append(f"{c},{A[c]['muted_ms']},{S[c]['muted_frac']:.2f},{S[c]['estoi']:.3f},"
                    f"{A[c]['naive_top1'] * 100:.1f},{A[c]['adaptive_top1'] * 100:.1f}")
    if titled:
        out.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    print(out, out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
