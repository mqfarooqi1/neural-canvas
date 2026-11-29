"""
=============================================================================
 SEMANTIC SPACE EXPLORER  —  a visual demonstration of RAG retrieval
=============================================================================

RAG ("Retrieval-Augmented Generation") works by turning text into vectors and
finding the ones closest in MEANING to your question. That "meaning space" is
usually invisible. This script makes it VISIBLE.

It embeds a small library of sentences, flattens the high-dimensional meaning
space down to 2D, and then -- for any question you ask -- it lights up the
documents the model would retrieve, drawing glowing beams from your query to
its nearest neighbours. You can literally watch semantic search happen.

WHAT YOU SEE
------------
   * every document is a star, positioned by MEANING (similar ideas cluster)
   * brightness + size  = how relevant that document is to your question
   * the gold star      = your question, placed in the same meaning space
   * glowing beams       = the top matches RAG would feed to the LLM
   * the side panels     = ranked similarity scores + the retrieved context

SETUP (run once)
----------------
    pip install -r requirements.txt

RUN
---
    python rag_visual.py              # saves the images, then opens the first
    python rag_visual.py --no-show    # saves the images only

A high-resolution image is saved for every example query into  visuals/ .
=============================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox
from sklearn.decomposition import PCA

from embeddings import embed

# --------------------------------------------------------------------------
# Look & feel
# --------------------------------------------------------------------------
BG       = "#0d1117"     # deep GitHub-dark background
FG       = "#e6edf3"     # light text
ACCENT   = "#f5c542"     # gold (the query)
GRID     = "#21262d"
CMAP     = "plasma"      # similarity colour map (dark purple -> bright yellow)
OUT_DIR  = Path(__file__).resolve().parent / "visuals"
TOP_K    = 3             # how many documents RAG retrieves


# --------------------------------------------------------------------------
# A small, deliberately MULTI-TOPIC library so meaning-clusters are visible.
# --------------------------------------------------------------------------
CORPUS = [
    # --- space ---
    "Astronauts aboard the space station watch sixteen sunrises every day.",
    "A rover drilled into red Martian rock searching for ancient microbes.",
    "The telescope captured galaxies whose light is billions of years old.",
    "Rockets burn liquid oxygen and hydrogen to escape Earth's gravity.",
    # --- cooking ---
    "Slowly caramelised onions give the soup a deep, sweet richness.",
    "Fold the egg whites gently so the souffle rises tall and airy.",
    "A cast-iron pan sears the steak into a crackling brown crust.",
    "Fresh basil and ripe tomatoes make the simplest pasta sing.",
    # --- music ---
    "The cellist drew a long, mournful note across the silent hall.",
    "A heavy bassline made the entire dance floor move as one.",
    "She layered soft harmonies over a gentle acoustic guitar.",
    "The drummer counted in and the whole band roared to life.",
    # --- AI / machine learning ---
    "Neural networks adjust their weights by learning from example data.",
    "A language model predicts the next word from everything before it.",
    "Gradient descent nudges parameters downhill to reduce the error.",
    "Training on more data usually helps a model generalise better.",
    # --- ocean ---
    "Bioluminescent plankton lit the night waves an electric blue.",
    "A humpback whale breached, crashing back into the cold grey sea.",
    "Coral reefs shelter a quarter of all known marine species.",
]

# Great, varied example questions (note: they share almost NO words with the
# documents they should match -- proving this is meaning, not keywords).
EXAMPLE_QUERIES = [
    "How does a computer learn patterns from examples?",
    "What can I make for a cosy homemade dinner tonight?",
    "Tell me about humanity exploring other worlds.",
    "Describe the mysterious creatures of the deep ocean.",
]


# --------------------------------------------------------------------------
# Embed the library once and flatten it to 2D for plotting.
# --------------------------------------------------------------------------
def build_space():
    doc_vecs = embed(CORPUS)
    pca = PCA(n_components=2, random_state=0).fit(doc_vecs)
    doc_xy = pca.transform(doc_vecs)
    return doc_vecs, pca, doc_xy


def retrieve(query, doc_vecs):
    """Return cosine similarities and the indices of the top matches."""
    q = embed([query])
    sims = (doc_vecs @ q[0])                       # cosine sim (vectors are unit length)
    order = np.argsort(sims)[::-1]
    return sims, order, q


# --------------------------------------------------------------------------
# Draw one beautiful frame for a single query.
# --------------------------------------------------------------------------
# Where a document's label may go, relative to its point: offset in points,
# then alignment. Tried in order, nearest first; in a crowded cluster a label
# can move out into clear space, and the far ones get a leader line.
_DIRECTIONS = [(0.3, 1, "left", "bottom"), (0.3, -1, "left", "top"),
               (-0.3, 1, "right", "bottom"), (-0.3, -1, "right", "top"),
               (1, 0, "left", "center"), (-1, 0, "right", "center")]
LABEL_SPOTS = [
    (10, 10, "left", "bottom"), (10, -10, "left", "top"),
    (-10, 10, "right", "bottom"), (-10, -10, "right", "top"),
    (0, 18, "center", "bottom"), (0, -18, "center", "top"),
] + [(dx * d, dy * d, ha, va) for d in (32, 56, 80) for dx, dy, ha, va in _DIRECTIONS]


def _area(box: Bbox | None) -> float:
    return 0.0 if box is None else max(box.width, 0.0) * max(box.height, 0.0)


# Where the query's own label may go: under, over, left of or right of the star.
QUERY_SPOTS = [
    (0, -20, "center", "top"), (0, 22, "center", "bottom"),
    (-20, 0, "right", "center"), (20, 0, "left", "center"),
]


def place_labels(fig, ax, topk, doc_xy, q_xy) -> None:
    """Label the query and the retrieved documents, each in the first spot
    that stays inside the plot and clear of every point, every beam and every
    label already placed. If no spot is completely clear, take the one that
    overlaps least, never one that leaves the plot. Call it once the layout is
    final: it measures the real text boxes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    per_pt = fig.dpi / 72  # pixels per point

    def disc(x: float, y: float, radius_pt: float) -> Bbox:
        r = radius_pt * per_pt
        return Bbox.from_extents(x - r, y - r, x + r, y + r)

    def line(x0: float, y0: float, x1: float, y1: float, radius_pt: float) -> list[Bbox]:
        """A straight line as a row of small discs, so it can be avoided too."""
        n = max(3, int(np.hypot(x1 - x0, y1 - y0) / (2.5 * radius_pt * per_pt)))
        return [disc(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius_pt)
                for t in np.linspace(0, 1, n)[1:-1]]

    sx, sy = ax.transData.transform(q_xy)
    pts = ax.transData.transform(doc_xy)
    dots = {i: disc(x, y, 12 if i in topk else 8) for i, (x, y) in enumerate(pts)}
    beams = [d for i in topk for d in line(sx, sy, *pts[i], 3)]

    def best_spot(text, xy, spots, obstacles, style) -> tuple[tuple, Bbox, list[Bbox]]:
        """obstacles: (box, weight) pairs. Covering the star or another label
        weighs more than clipping a dim point. A far spot's leader line is
        scored too, so it does not run through a label already placed."""
        obs = np.array([o.extents for o, _ in obstacles]).reshape(-1, 4)
        weights = np.array([w for _, w in obstacles], dtype=float)

        def cost_of(boxes: list[Bbox]) -> float:
            """Weighted overlap area of boxes with every obstacle, all at once."""
            if not boxes:
                return 0.0
            b = np.array([x.extents for x in boxes])[:, None, :]
            w = np.minimum(b[..., 2], obs[:, 2]) - np.maximum(b[..., 0], obs[:, 0])
            h = np.minimum(b[..., 3], obs[:, 3]) - np.maximum(b[..., 1], obs[:, 1])
            return float((w.clip(0) * h.clip(0) * weights).sum())

        px, py = ax.transData.transform(xy)
        best = None
        for spot in spots:
            dx, dy, ha, va = spot
            # Measure the text box alone: a leader line's extent would make a
            # distant spot look as crowded as the point it starts from.
            probe = ax.annotate(text, xy, xytext=(dx, dy), ha=ha, va=va, **style)
            box = probe.get_window_extent(renderer).padded(5)
            probe.remove()
            far = abs(dx) > 20 or abs(dy) > 20
            lead = line(px, py, *box.corners().mean(axis=0), 2) if far else []
            lead = [d for d in lead if not box.overlaps(d)]  # the part outside the label
            outside = _area(box) - _area(Bbox.intersection(box, frame))
            cost = (cost_of([box]) + cost_of(lead)
                    + 1000 * outside + 0.5 * np.hypot(dx, dy))  # nearer is better
            if best is None or cost < best[0]:
                best = (cost, spot, box, lead)
        return best[1], best[2], best[3]

    qstyle = dict(textcoords="offset points", color=ACCENT, fontsize=11,
                  fontweight="bold", zorder=7)
    (dx, dy, ha, va), qbox, _ = best_spot(
        "your query", q_xy, QUERY_SPOTS,
        [(d, 1) for d in dots.values()] + [(b, 1) for b in beams], qstyle)
    ax.annotate("your query", q_xy, xytext=(dx, dy), ha=ha, va=va, **qstyle)

    taken = [(disc(sx, sy, 17), 5), (qbox, 5)] + [(b, 1) for b in beams]
    style = dict(textcoords="offset points", color=FG, fontsize=8.5, zorder=6,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#161b22", ec=ACCENT, alpha=0.85))
    leader = dict(arrowstyle="-", color=ACCENT, lw=0.8, alpha=0.7, shrinkB=9)
    for i in topk:
        words = CORPUS[i][:42] + ("..." if len(CORPUS[i]) > 42 else "")
        others = taken + [(d, 2 if j in topk else 1) for j, d in dots.items() if j != i]
        (dx, dy, ha, va), box, lead = best_spot(words, doc_xy[i], LABEL_SPOTS, others, style)
        ax.annotate(words, doc_xy[i], xytext=(dx, dy), ha=ha, va=va,
                    arrowprops=leader if lead else None, **style)
        taken += [(box, 5)] + [(d, 3) for d in lead]


def draw(query, sims, order, doc_xy, pca, q_vec, index, total):
    # Normalise similarities to 0..1 for colour/size mapping.
    s_min, s_max = sims.min(), sims.max()
    norm = (sims - s_min) / (s_max - s_min + 1e-9)

    # Place the query inside the SAME 2D meaning space.
    q_xy = pca.transform(q_vec)[0]

    fig = plt.figure(figsize=(15, 8.5), facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1.0], height_ratios=[1.4, 1.0],
                          wspace=0.18, hspace=0.28)

    # ===================== MAIN PANEL: the meaning galaxy =================
    ax = fig.add_subplot(gs[:, 0], facecolor=BG)
    ax.set_title("Semantic Space  —  where meaning lives",
                 color=FG, fontsize=15, fontweight="bold", pad=14, loc="left")

    topk = order[:TOP_K]

    # Glowing beams from the query to each retrieved document.
    for idx in topk:
        x = [q_xy[0], doc_xy[idx, 0]]
        y = [q_xy[1], doc_xy[idx, 1]]
        for lw, a in [(7, 0.06), (4, 0.12), (2, 0.25), (0.9, 0.7)]:   # halo -> core
            ax.plot(x, y, color=ACCENT, linewidth=lw, alpha=a, zorder=2,
                    solid_capstyle="round")

    # Soft halos around every document (brighter = more relevant).
    for size, a in [(1100, 0.05), (650, 0.08), (340, 0.14)]:
        ax.scatter(doc_xy[:, 0], doc_xy[:, 1], s=size * (0.35 + norm),
                   c=norm, cmap=CMAP, alpha=a, zorder=3, edgecolors="none")
    # Core document points.
    sc = ax.scatter(doc_xy[:, 0], doc_xy[:, 1], s=90 + 320 * norm,
                    c=norm, cmap=CMAP, zorder=4, edgecolors=BG, linewidths=1.2)

    # The query itself: a gold star. It and the retrieved documents are
    # labelled last, once the layout is final (place_labels).
    ax.scatter([q_xy[0]], [q_xy[1]], marker="*", s=900, c=ACCENT,
               edgecolors="white", linewidths=1.5, zorder=7)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(x=0.25, y=0.12)  # room for labels on documents near an edge
    for spine in ax.spines.values():
        spine.set_color(GRID)
    # Under the plot, where it cannot collide with the ranking beside it.
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03,
                      aspect=45)
    cb.set_label("relevance to your question", color=FG, fontsize=9)
    cb.ax.xaxis.set_tick_params(color=GRID)
    plt.setp(cb.ax.get_xticklabels(), color=FG, fontsize=8)
    cb.outline.set_edgecolor(GRID)

    # ===================== TOP-RIGHT: ranked similarity bars =============
    ax2 = fig.add_subplot(gs[0, 1], facecolor=BG)
    ax2.set_title("Retrieval ranking", color=FG, fontsize=12,
                  fontweight="bold", loc="left")
    show = order[:6]
    vals = sims[show]
    colors = [ACCENT if i in topk else "#3b4252" for i in show]
    ypos = np.arange(len(show))[::-1]
    ax2.barh(ypos, vals, color=colors, height=0.38)
    # Each document's words sit above its bar, inside the panel, so a long
    # one never spills into the plot beside it.
    for yp, v, i in zip(ypos, vals, show, strict=True):
        words = CORPUS[i] if len(CORPUS[i]) <= 50 else CORPUS[i][:48] + "..."
        ax2.text(0, yp + 0.27, words, va="bottom", ha="left", color=FG, fontsize=8)
        ax2.text(v + 0.01, yp, f"{v:.2f}", va="center", color=FG, fontsize=8)
    ax2.set_yticks([])
    ax2.set_ylim(-0.5, len(show) - 0.15)
    ax2.set_xlim(0, 1)
    ax2.tick_params(colors=FG)
    for spine in ax2.spines.values():
        spine.set_color(GRID)

    # ===================== BOTTOM-RIGHT: the RAG context ================
    ax3 = fig.add_subplot(gs[1, 1], facecolor=BG)
    ax3.axis("off")
    ax3.set_title("Context passed to the LLM", color=FG, fontsize=12,
                  fontweight="bold", loc="left")
    text = f"QUESTION:\n  {query}\n\nRETRIEVED CONTEXT:\n"
    for rank, idx in enumerate(topk, 1):
        text += f"  [{rank}] {CORPUS[idx]}\n"
    ax3.text(0.0, 0.86, text, va="top", ha="left", color=FG, fontsize=9,
             family="monospace", transform=ax3.transAxes, wrap=True)

    fig.suptitle("SEMANTIC SPACE EXPLORER", color=ACCENT, fontsize=20,
                 fontweight="bold", x=0.012, ha="left", y=0.985)

    place_labels(fig, ax, topk, doc_xy, q_xy)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"rag_query_{index}.png"
    fig.savefig(path, dpi=130, facecolor=BG, bbox_inches="tight")
    print(f"  saved {path}")
    return fig


# --------------------------------------------------------------------------
def main(show: bool = True) -> None:
    print("Loading the embedding model... (first run downloads ~90 MB)")
    print("Embedding the document library and building 2D meaning space...")
    doc_vecs, pca, doc_xy = build_space()

    print(f"\nRendering {len(EXAMPLE_QUERIES)} example queries:\n")
    first_fig = None
    for i, query in enumerate(EXAMPLE_QUERIES, 1):
        sims, order, q_vec = retrieve(query, doc_vecs)
        fig = draw(query, sims, order, doc_xy, pca, q_vec, i, len(EXAMPLE_QUERIES))
        if first_fig is None and show:
            first_fig = fig
        else:
            plt.close(fig)

    print(f"\nAll images are in {OUT_DIR}")
    if show:
        # plt.show() waits until the window is closed, which would hang an
        # automated run; --no-show skips it.
        print("Opening the first one... (close the window to finish)")
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip("= \n"))
    parser.add_argument("--no-show", action="store_true",
                        help="save the images without opening a window")
    main(show=not parser.parse_args().no_show)
