from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator


def bid_chart(estimates, our_bid):
    ordered = sorted(estimates, key=lambda row: row.percentiles[1] if row.percentiles else float("inf"))
    fig = Figure(figsize=(10, 1.8 + .58 * len(ordered)), layout="constrained", facecolor="#faf9f6")
    ax = fig.subplots()
    ax.set_facecolor("#faf9f6")
    ink, teal, accent = "#183832", "#167365", "#a13b13"
    labels = []
    for y, row in enumerate(ordered):
        if row.percentiles is None:
            labels.append(f"{row.name}  (no bids)")
            continue
        low, mid, high = row.percentiles
        labels.append(f"{row.name}   €{mid:,.0f}")
        ax.plot([low, high], [y, y], color="#93c8bc", lw=8, solid_capstyle="round")
        ax.plot(mid, y, "o", color=teal, markersize=9, markeredgecolor="white")
    ax.axvline(our_bid, color=accent, linestyle="--", linewidth=2)
    ax.set_title(f"Our recommended bid   €{our_bid:,.0f}", loc="left", color=accent, pad=14, weight="bold")
    ax.set_yticks(range(len(ordered)), labels)
    ax.set_ylim(len(ordered) - .45, -.55)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"€{x:,.0f}"))
    ax.tick_params(axis="both", length=0, pad=8, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d8e0dc", lw=.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Simulated bid price", color=ink, labelpad=9)
    return fig
