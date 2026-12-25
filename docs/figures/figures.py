"""Run with Python and matplotlib from a full clone of nanogpt-speedrun."""
from pathlib import Path
import re
import statistics
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#14263c", "#4a6074", "#dce4ea"
BLUE, PURPLE, GREEN, GRAY = "#1864bb", "#6144bc", "#097958", "#63798c"
POOLS = [
    ("8cc2da958893ce754a16dc0c09ff4efc1f4cc119", "2026-11-15_StratifiedSoftmaxTail", 18),
    ("60482403f0a93c285d8e133c853e6b186c9818fc", "2026-12-06_PairedWindowScheduleOn92", 12),
]


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf-8", errors="replace")


def read_runs(pool, arm):
    sha, folder, n = POOLS[pool]
    prefix = f"records/track_1_short/{folder}/{arm}"
    runs = []
    for path in git("ls-tree", "-r", "--name-only", sha, prefix).splitlines():
        if path.endswith(".txt"):
            log = git("show", f"{sha}:{path}")
            (loss, ms), = re.findall(r"^step:1194/1194 val_loss:([\d.]+) train_time:(\d+)ms", log, re.M)
            runs.append((int(ms) / 1000, float(loss)))
    assert len(runs) == (n if arm == "this_pr" else n // 2)
    times, losses = zip(*runs)
    print(folder, arm, len(times), statistics.mean(times), statistics.stdev(times), statistics.mean(losses))
    return sorted(times)


def clusters(xs):
    placed = []
    for x in xs:
        for i in range(25):
            level = ((i + 1) // 2) * (-1 if i % 2 else 1)
            if all(y != level or x - prev > .026 for prev, y in placed):
                placed.append((x, level))
                break
    assert len(placed) == len(xs)
    mid = (max(y for _, y in placed) + min(y for _, y in placed)) / 2
    return [(y - mid) * .095 for _, y in placed]


def draw(pool):
    color = [BLUE, PURPLE][pool]
    base, trial = [read_runs(pool, a) for a in ("baseline", "this_pr")]
    saving = statistics.mean(base) - statistics.mean(trial)
    print(saving, 100 * saving / statistics.mean(base))
    fig = plt.figure(figsize=(11, 3.18), dpi=160, facecolor="#fafcfe")
    fig.text(.04, .84, ["Output IDs per row", "Look-back in tokens"][pool],
             fontsize=16, weight="bold", color=INK)
    fig.text(.04, .736, ["Steps 965–1,106   ·   One square = 1,024 IDs",
                         "Paired layers 0, 2 and 5   ·   By training stage"][pool],
             fontsize=10.4, color=MUTED)
    fig.text(.548, .84, f"{saving:.3f} s saved per run", fontsize=16, weight="bold", color=color)
    fig.text(.548, .736, "Training time in seconds   ·   Each dot is one run", fontsize=10.4, color=MUTED)
    fig.add_artist(plt.Line2D([.515, .515], [.115, .9], transform=fig.transFigure, color=GRID))
    ax = fig.add_axes([.04, .12, .438, .555])
    ax.set(xlim=(0, 24), ylim=(0, 2.4))
    ax.axis("off")
    if pool == 0:
        for y, count, label in [(1.52, 24, "Record 92    24,576"), (.52, 8, "Stratified    8,192")]:
            ax.text(0, y + .37, label, fontsize=11, weight="bold", color=INK)
            for i in range(count):
                c = GRAY if count == 24 else GREEN if i < 6 else PURPLE
                ax.add_patch(Rectangle((i, y), .86, .214, color=c, lw=0))
        ax.text(0, .04, "6,144 exact", color=GREEN, weight="bold", fontsize=10.4)
        ax.text(7.5, .04, "+  2,048 weighted samples", color=PURPLE, weight="bold", fontsize=10.4)
    else:
        for i, stage in enumerate(["1", "2", "3", "Taper", "Final"]):
            x = 7 + 3.7 * i
            ax.text(x, 2.06, stage, ha="center", color=MUTED, fontsize=10.5)
            for y, values, tint, col in [(1.21, [64,192,320,320,384], "#e4ebf1", INK),
                                        (.35, [64,64,64,128,128], "#ece8fc", PURPLE)]:
                ax.add_patch(Rectangle((x - 1.76, y), 3.52, .76, fc=tint))
                ax.text(x, y + .38, str(values[i]), ha="center", va="center", weight="bold", fontsize=12, color=col)
        ax.text(0, 1.59, "Record 92", va="center", fontsize=10.4, weight="bold", color=INK)
        ax.text(0, .73, "Capped", va="center", fontsize=10.4, weight="bold", color=PURPLE)
    ax = fig.add_axes([.548, .22, .408, .445], facecolor="none")
    start = [39.6, 39.9][pool]
    ax.set(xlim=(start, start + .75), ylim=(-.51, 1.53), yticks=[])
    ax.set_xticks([start + k / 10 for k in (0, 2, 4, 6)])
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(GRID)
    for y, times, c, label, align in [(1, base, GRAY, "Record 92", "left"),
                                       (0, trial, color, ["Stratified", "Capped"][pool], "right")]:
        ax.axhline(y, color=GRID, lw=.9, zorder=-1)
        ax.scatter(times, [y + offset for offset in clusters(times)], s=28, color=c, edgecolors="white", lw=.65)
        ax.text(start if y else start + .75, y + .08,
                f"{label}   {statistics.mean(times):.3f} s", va="bottom", ha=align, color=c, weight="bold", fontsize=11)
    fig.text(.955, .045, f"8 × H100   /   PR #{[403,418][pool]}   /   {len(trial)} test + {len(base)} baseline runs",
             ha="right", fontsize=8.6, color=MUTED)
    fig.savefig(OUT / ["softmax.png", "attention.png"][pool])
    plt.close(fig)


if __name__ == "__main__":
    for index in range(2):
        draw(index)
