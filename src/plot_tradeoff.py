"""보안성-음성 품질 트레이드오프 그래프: 가로 = 음성 명료도(ESTOI), 세로 = Adaptive 공격자 Top-1 정확도.

Naive 공격자 정확도 범위는 부제에 표기하며, 동일 수치를 CSV로도 저장한다.

    .venv/bin/python -I src/plot_tradeoff.py 공격.json 말소리.json 그림.png [배경만.json] [데이터 설명] [notitle]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for name in ["Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Malgun Gothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

TEXT, TEXT2, GRID = "#111111", "#6b6860", "#d8d4cb"
BLUE, VERMILION, INK = "#1648d6", "#e03e2d", "#111111"

# 점 라벨 위치: (글자 위치 오프셋 pt, 정렬) 또는 ("arrow", 데이터 좌표 x, y, 정렬)
LABELS = {
    "holes:20": ((-12, 2), "right"), "holes:40": ((12, -2), "left"), "holes:60": ((12, -2), "left"),
    "holes:80": ((0, -20), "center"), "holes:120": ((6, -18), "left"),
    "long:150": ((0, 13), "center"), "long:300": ("arrow", 0.015, 18, "left"),
    "none": ((12, -1), "left"), "deepfilter": ((0, 15), "center"), "burst": ("arrow", 0.13, 27, "left"),
}
NAMES = {
    "none": "방어 없음",
    "deepfilter": "DeepFilterNet3 (전 구간)",
    "burst": "타건 구간 전체 마스킹 (비발화 모드)",
    "long:300": "단일 300ms",
}


def label(ax, c, x, y, text):
    spec = LABELS.get(c)
    if spec is None:
        return
    weight = "bold" if c in ("holes:80", "none", "deepfilter") else "medium"
    if spec[0] == "arrow":
        _, tx, ty, ha = spec
        ax.annotate(text, (x, y), xytext=(tx, ty), textcoords="data", fontsize=10.5, fontweight=weight, color=TEXT, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=1.0, shrinkA=3, shrinkB=6))
    else:
        off, ha = spec
        ax.annotate(text, (x, y), textcoords="offset points", xytext=off, fontsize=10.5, fontweight=weight, color=TEXT, ha=ha, va="center")


def main():
    atk = json.loads(Path(sys.argv[1]).read_text())
    sp = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3])
    bg = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    source = sys.argv[5] if len(sys.argv) > 5 else "MacBook Pro 키 입력 녹음"
    titled = not (len(sys.argv) > 6 and sys.argv[6] == "notitle")
    SURFACE = "#ffffff" if titled else "#f4f2ed"
    floor = json.loads(bg.read_text())["top1"] if bg and bg.exists() else None
    A = {r["cond"]: r for r in atk["rows"]}
    S = {r["cond"]: r for r in sp["rows"]}
    conds = [c for c in A if c in S]
    naive = [A[c]["naive_top1"] * 100 for c in conds if c != "none"]

    fig, ax = plt.subplots(figsize=(10.6, 6.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#111111")
        ax.spines[side].set_linewidth(1.1)
    ax.tick_params(colors=TEXT2, labelsize=11, width=1.0)
    ax.grid(True, color=GRID, lw=0.75, ls="-", alpha=0.85)
    ax.set_axisbelow(True)
    ax.axhline(atk["chance"] * 100, color=TEXT2, lw=1.0, ls=(0, (4, 3)))
    ax.text(0.99, atk["chance"] * 100 - 1.0, "무작위 추측 2.8%", color=TEXT2, fontsize=10, ha="right", va="top")
    if floor is not None:
        ax.axhline(floor * 100, color="#a8a39a", lw=1.0, ls=(0, (2, 2)))
        ax.text(0.99, floor * 100 + 1.3, f"배경 소음 단독 {floor * 100:.0f}%", color=TEXT2, fontsize=10, ha="right")

    for prefix, color, name in [
        ("holes", BLUE, "Key-down/up 분할 마스킹 (각 L ms)"),
        ("long", VERMILION, "Key-down 단일 마스킹 (Key-up 미사용)"),
    ]:
        cs = sorted([c for c in conds if c.startswith(prefix)], key=lambda c: int(c.split(":")[1]))
        xs, ys = [S[c]["estoi"] for c in cs], [A[c]["adaptive_top1"] * 100 for c in cs]
        ax.plot(xs, ys, color=color, lw=2.4, marker="o", ms=8.5, mec=SURFACE, mew=1.8, label=name, zorder=3)
        for c, x, y in zip(cs, xs, ys):
            label(ax, c, x, y, NAMES.get(c, f"{c.split(':')[1]}ms"))
    first = True
    for c in ["none", "deepfilter", "burst"]:
        if c in A and c in S:
            x, y = S[c]["estoi"], A[c]["adaptive_top1"] * 100
            ax.plot([x], [y], marker="D", ms=8.5, color=INK, mec=SURFACE, mew=1.8, ls="none", zorder=4, label="비교 기준" if first else None)
            first = False
            label(ax, c, x, y, NAMES[c])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-5, 100)
    ax.set_xlabel("음성 명료도 (ESTOI · 초당 4타 발화 구간, 1.0 = 원본 음성)", color=TEXT2, fontsize=11.5, labelpad=8)
    ax.set_ylabel("Adaptive 공격자 정확도 (%)", color=TEXT2, fontsize=11.5, labelpad=8)
    if titled:
        fig.suptitle("마스킹 길이와 음성 명료도의 트레이드오프", color=TEXT, fontsize=16, fontweight="bold", x=0.065, ha="left", y=0.97)
    fig.text(
        0.065, 0.885 if titled else 0.945,
        f"{source} · 발화 {sp['n_utts']}건 + 타건 10회 합성 · 잡음 채움 기준 · Naive 공격자 전 구간 {min(naive):.1f}~{max(naive):.1f}%",
        color=TEXT2, fontsize=10.5, ha="left",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=10.5, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.02, 1, 0.87 if titled else 0.92))
    fig.savefig(out, dpi=180, facecolor=SURFACE)
    rows = ["방어,키당 마스킹 ms,구간 마스킹 비율,ESTOI,naive %,adaptive %"]
    for c in conds:
        rows.append(f"{c},{A[c]['muted_ms']},{S[c]['muted_frac']:.2f},{S[c]['estoi']:.3f},"
                    f"{A[c]['naive_top1'] * 100:.1f},{A[c]['adaptive_top1'] * 100:.1f}")
    if titled:
        out.with_suffix(".csv").write_text("\n".join(rows) + "\n")
    print(out, out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
