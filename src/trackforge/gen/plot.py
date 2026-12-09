from pathlib import Path

import numpy as np

from trackforge.gen.geometry import signed_area
from trackforge.gen.track import KERB, Track

ASPHALT_COLOR = "#3a3d42"

GRASS_COLOR = "#2f6b33"

KERB_COLORS = ("#d62828", "#f1f1f1")


def draw_track(ax, track: Track, title: str | None = None) -> None:
    from matplotlib.collections import LineCollection

    ax.set_facecolor(GRASS_COLOR)

    inner, outer = sorted((track.left, track.right), key=lambda e: abs(signed_area(e)))

    ax.fill(outer[:, 0], outer[:, 1], color=ASPHALT_COLOR, lw=0)

    ax.fill(inner[:, 0], inner[:, 1], color=GRASS_COLOR, lw=0)

    for side, edge in enumerate((track.left, track.right)):
        nxt = np.roll(edge, -1, axis=0)

        kerb = track.surface[:, side] == KERB

        idx = np.flatnonzero(kerb)

        if len(idx):
            segs = np.stack([edge[idx], nxt[idx]], axis=1)

            colors = [KERB_COLORS[(i // 3) % 2] for i in idx]

            ax.add_collection(LineCollection(segs, colors=colors, linewidths=1.6))

    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])

        ax.plot(closed[:, 0], closed[:, 1], color="white", lw=0.4, alpha=0.7)

    ax.plot(*np.stack([track.left[0], track.right[0]]).T, color="white", lw=2.2)

    tip = track.center[0] + track.tangent[0] * 30

    ax.annotate("", xy=tip, xytext=track.center[0], arrowprops={"arrowstyle": "->", "color": "#ffd166", "lw": 1.4})

    ax.set_aspect("equal")

    ax.set_xticks([])

    ax.set_yticks([])

    pad = 20

    ax.set_xlim(track.center[:, 0].min() - pad, track.center[:, 0].max() + pad)

    ax.set_ylim(track.center[:, 1].min() - pad, track.center[:, 1].max() + pad)

    if title:
        ax.set_title(title, fontsize=7, color="#e6e6e6")


def grid_figure(tracks: list[tuple[Track, str]], out: str | Path, cols: int = 5) -> Path:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    rows = int(np.ceil(len(tracks) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2), dpi=130)

    for ax in np.ravel(axes):
        ax.axis("off")

    for ax, (track, title) in zip(np.ravel(axes), tracks):
        ax.axis("on")

        draw_track(ax, track, title)

    fig.tight_layout()

    out = Path(out)

    out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out, facecolor="#1b1d21")

    plt.close(fig)

    return out
