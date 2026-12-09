"""One look for every chart in this project."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.figsize": (10, 4.8), "figure.dpi": 120, "savefig.bbox": "tight",
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False,
})


def note(ax, text="Synthetic data (rules planted on purpose)", y=-0.2):
    ax.text(0, y, text, transform=ax.transAxes, color=INK2, fontsize=10, parse_math=False)


def date_axis(ax, every_days=7):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=every_days))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
