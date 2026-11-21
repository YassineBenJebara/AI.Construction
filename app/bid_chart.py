"""Charts for the bid section, in the app's blue-and-white style (matplotlib).

- bid_chart:     what each competitor might bid (Yassine's chart, restyled)
- tenders_chart: the 10,000 simulated tenders: competitor bid to beat vs our bid
- profit_chart:  our profit in the tenders we win; the red part is the winner's curse
"""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Same colours as app/main.py and .streamlit/config.toml
BLUE = "#1F3A5F"        # our bid, titles
MID = "#4A6F9C"         # competitor medians, histogram bars
LIGHT = "#C9D6E6"       # ranges, lost tenders
GRID = "#E1E8F0"
INK = "#1B2430"
MUTED = "#5B6B7F"
RED = "#C0392B"         # money lost
WHITE = "#FFFFFF"

EUR = FuncFormatter(lambda x, _: f"−€{abs(x):,.0f}" if x < 0 else f"€{x:,.0f}")


def _style(ax, xlabel):
    ax.set_facecolor(WHITE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(EUR)
    ax.tick_params(axis="both", length=0, pad=8, colors=INK, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=9, fontsize=9)


def bid_chart(estimates, our_bid):
    """Median and 10–90 % range of each competitor's simulated bid, with our recommended bid."""
    ordered = sorted(estimates, key=lambda row: row.percentiles[1] if row.percentiles else float("inf"))
    fig = Figure(figsize=(10, 1.8 + .58 * len(ordered)), layout="constrained", facecolor=WHITE)
    ax = fig.subplots()
    labels = []
    for y, row in enumerate(ordered):
        if row.percentiles is None:
            labels.append(f"{row.name}  (no bids)")
            continue
        low, mid, high = row.percentiles
        labels.append(f"{row.name}   €{mid:,.0f}")
        ax.plot([low, high], [y, y], color=LIGHT, lw=8, solid_capstyle="round")
        ax.plot(mid, y, "o", color=MID, markersize=9, markeredgecolor=WHITE)
    ax.axvline(our_bid, color=BLUE, linestyle="--", linewidth=2)
    ax.set_title(f"Our recommended bid   €{our_bid:,.0f}", loc="left", color=BLUE, pad=14, weight="bold")
    ax.set_yticks(range(len(ordered)), labels)
    ax.set_ylim(len(ordered) - .45, -.55)
    _style(ax, "Simulated bid price")
    ax.tick_params(axis="y", labelsize=10)
    return fig


def tenders_chart(decisive_bid, our_bid, award_rule="lowest"):
    """Histogram of the competitor bid we had to beat in each simulated tender.

    Bars to the right of our bid (dark) are tenders we win; bars to the left (light) we lose.
    """
    bids = np.asarray(decisive_bid, dtype=float)
    bids = bids[np.isfinite(bids)]
    fig = Figure(figsize=(10, 3.4), layout="constrained", facecolor=WHITE)
    ax = fig.subplots()
    if bids.size == 0:
        ax.text(.5, .5, "No competitor bids in the simulation", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return fig
    lo, hi = np.percentile(bids, [0.5, 99.5])
    lo, hi = min(lo, our_bid), max(hi, our_bid)
    edges = np.linspace(lo - (hi - lo) * .03, hi + (hi - lo) * .03, 60)
    counts, edges = np.histogram(np.clip(bids, edges[0], edges[-1]), bins=edges)
    centers, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    won = centers > our_bid
    ax.bar(centers[~won], counts[~won], width[~won], color=LIGHT, edgecolor=WHITE, linewidth=.5,
           label="We lose (a competitor is cheaper)")
    ax.bar(centers[won], counts[won], width[won], color=MID, edgecolor=WHITE, linewidth=.5,
           label="We win")
    ax.axvline(our_bid, color=BLUE, linestyle="--", linewidth=2)
    share = float((bids > our_bid).mean())
    what = "lowest" if award_rule == "lowest" else "second-lowest"
    ax.set_title(f"{bids.size:,} simulated tenders · {what} competitor bid vs our bid €{our_bid:,.0f} · "
                 f"we win {share:.0%}", loc="left", color=BLUE, pad=12, weight="bold", fontsize=11)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    _style(ax, f"{what.capitalize()} competitor bid in each simulated tender")
    return fig


def profit_chart(profit, wins):
    """Histogram of our profit in the tenders we win. Below €0 (red) = the winner's curse."""
    p = np.asarray(profit, dtype=float)[np.asarray(wins, dtype=bool)]
    fig = Figure(figsize=(10, 3.2), layout="constrained", facecolor=WHITE)
    ax = fig.subplots()
    if p.size == 0:
        ax.text(.5, .5, "We win no simulated tender at this markup", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return fig
    lo, hi = np.percentile(p, [0.5, 99.5])
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = (hi - lo) * .03 or 1.0
    edges = np.linspace(lo - pad, hi + pad, 50)
    if not np.any(np.isclose(edges, 0.0)):        # put a bin edge exactly at €0, so no bar mixes loss and profit
        edges = np.sort(np.append(edges, 0.0))
    counts, edges = np.histogram(np.clip(p, edges[0], edges[-1]), bins=edges)
    centers, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    loss = centers < 0
    ax.bar(centers[loss], counts[loss], width[loss], color=RED, alpha=.85, edgecolor=WHITE, linewidth=.5,
           label="Loss: we won, but the job costs more than our bid")
    ax.bar(centers[~loss], counts[~loss], width[~loss], color=MID, edgecolor=WHITE, linewidth=.5, label="Profit")
    ax.axvline(0, color=INK, linewidth=1)
    curse = float((p < 0).mean())
    ax.set_title(f"Profit in the {p.size:,} tenders we win · average €{p.mean():,.0f} · "
                 f"{curse:.0%} of wins lose money (winner's curse)", loc="left", color=BLUE, pad=12,
                 weight="bold", fontsize=11)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    _style(ax, "Our profit per won tender")
    return fig


def paths_chart(profit, wins, planned, n_lines=300, shown=None, seed=7):
    """Fan chart: how our profit develops during the build in won tenders.

    Every line starts at the planned profit (bid − cost estimate) and ends at that run's real
    simulated profit. The wiggle in between is illustrative (a Brownian bridge); the end points
    are the actual Monte Carlo results. Red = the job ends below €0.
    """
    from matplotlib.collections import LineCollection

    p = np.asarray(profit, dtype=float)[np.asarray(wins, dtype=bool)]
    fig = Figure(figsize=(10, 4.2), layout="constrained", facecolor=WHITE)
    ax = fig.subplots()
    if p.size == 0:
        ax.text(.5, .5, "We win no simulated tender at this markup", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return fig
    end = p[:n_lines]
    n = end.size
    shown = n if shown is None else max(1, min(shown, n))

    steps = 40
    t = np.linspace(0, 1, steps + 1)
    rng = np.random.default_rng(seed)                       # fixed seed: same lines in every frame
    walk = np.concatenate([np.zeros((n, 1)), rng.normal(0, 1, (n, steps)).cumsum(axis=1)], axis=1)
    walk /= np.sqrt(steps)
    bridge = walk - t * walk[:, -1:]                        # 0 at start and end
    scale = max(np.std(end - planned), abs(planned) * .05, 1.0) * .8
    paths = planned + (end - planned)[:, None] * t + scale * bridge

    x = t * 100
    lost = end < 0
    idx = np.arange(n) < shown
    for mask, colour, alpha, z in ((idx & ~lost, MID, .22, 2), (idx & lost, RED, .45, 3)):
        segs = [np.column_stack([x, row]) for row in paths[mask]]
        if segs:
            ax.add_collection(LineCollection(segs, colors=colour, linewidths=.8, alpha=alpha, zorder=z))

    ax.axhline(0, color=INK, lw=1, zorder=4)
    ax.axhline(planned, color=BLUE, lw=1.2, ls="--", zorder=4)
    ax.text(100.5, planned, " planned", va="center", color=BLUE, fontsize=9)
    ax.text(100.5, 0, " break-even", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    lo, hi = np.percentile(paths, [0.5, 99.5])
    pad = (hi - lo) * .05
    ax.set_ylim(min(lo, 0) - pad, max(hi, planned) + pad)

    share = float(lost[:shown].mean())
    ax.set_title(f"{shown:,} of {n:,} won tenders drawn · {share:.0%} end below €0",
                 loc="left", color=BLUE, pad=12, weight="bold", fontsize=11)
    ax.set_facecolor(WHITE)
    ax.yaxis.set_major_formatter(EUR)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.tick_params(axis="both", length=0, pad=8, colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Construction progress", color=MUTED, labelpad=9, fontsize=9)
    ax.set_ylabel("Profit forecast", color=MUTED, labelpad=9, fontsize=9)
    return fig
