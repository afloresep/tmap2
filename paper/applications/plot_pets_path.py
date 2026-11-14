"""Render the Oxford-IIIT Pets cat-to-dog tree path as a filmstrip figure.

Lays out the unique TMAP tree path from a Persian cat to a Yorkshire Terrier as
an ordered strip of real test images. The cat/dog species boundary falls between
the two Sphynx images and the first Chihuahua, where a hairless cat and a small
short-haired dog are the genuine visual bridge the classifier places between the
species.

Output:
    paper/images/pets_cat_dog_path.png
    paper/images/pets_cat_dog_path.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

IMG_DIR = Path(__file__).resolve().parent.parent / "images"

# (filename, breed label, species) in path order from Persian cat to Yorkshire dog.
PATH = [
    ("persian 1.png", "Persian", "cat"),
    ("persian2.png", "Persian", "cat"),
    ("maine_coon3.png", "Maine Coon", "cat"),
    ("british_shorthair4.png", "British Shorthair", "cat"),
    ("russian_blue5.png", "Russian Blue", "cat"),
    ("egyptian_mau6.png", "Egyptian Mau", "cat"),
    ("sphynx7.png", "Sphynx", "cat"),
    ("sphynx8.png", "Sphynx", "cat"),
    ("Chihuahua9.png", "Chihuahua", "dog"),
    ("Chihuahua10.png", "Chihuahua", "dog"),
    ("miniature pincher 11.png", "Min. Pinscher", "dog"),
    ("American Pit Bull Terrier12.png", "Am. Pit Bull", "dog"),
    ("Staffordshire Bull Terrier 13.png", "Staffordshire BT", "dog"),
    ("Beagle 14.png", "Beagle", "dog"),
    ("Basset Hound 15.png", "Basset Hound", "dog"),
    ("English Setter 16.png", "English Setter", "dog"),
    ("English Cocker Spaniel 17.png", "Eng. Cocker Spaniel", "dog"),
    ("Yorkshire Terrier 18.png", "Yorkshire Terrier", "dog"),
]

CAT_COLOR = "#2a9d8f"   # teal
DOG_COLOR = "#e76f51"   # warm orange
THUMB = 256             # square thumbnail size in px


def square_thumb(path: Path, size: int = THUMB) -> Image.Image:
    """Center-crop to square, then resize to size x size."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    n = len(PATH)
    boundary = next(i for i, (_, _, sp) in enumerate(PATH) if sp == "dog")
    ncols = (n + 1) // 2          # 9 per row for n = 18
    nrows = 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(1.15 * ncols, 4.0))
    fig.subplots_adjust(left=0.006, right=0.994, top=0.88, bottom=0.08,
                        wspace=0.14, hspace=0.40)
    pos = {}  # global index -> (row, col)

    for i, (fname, breed, species) in enumerate(PATH):
        r, c = divmod(i, ncols)
        pos[i] = (r, c)
        ax = axes[r][c]
        ax.imshow(square_thumb(IMG_DIR / fname))
        ax.set_xticks([])
        ax.set_yticks([])
        color = CAT_COLOR if species == "cat" else DOG_COLOR
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.4)
        # index above, breed below
        ax.text(0.5, 1.06, str(i + 1), transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9, color="#666")
        ax.text(0.5, -0.07, breed, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.0, color=color)

    fig.canvas.draw()

    def center_y(r, c):
        b = axes[r][c].get_position()
        return (b.y0 + b.y1) / 2

    # Connecting arrows between consecutive thumbnails.
    for i in range(n - 1):
        r0, c0 = pos[i]
        r1, c1 = pos[i + 1]
        b0 = axes[r0][c0].get_position()
        b1 = axes[r1][c1].get_position()
        is_boundary = (i + 1) == boundary
        color = "#c0392b" if is_boundary else "#999"
        lw = 1.6 if is_boundary else 1.0
        if r0 != r1:
            continue  # reading order across the row break is implied; no arrow
        y = center_y(r0, c0)
        arrow = FancyArrowPatch(
            (b0.x1, y), (b1.x0, y), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, zorder=10)
        fig.add_artist(arrow)

    # Species-boundary marker between Sphynx (8) and Chihuahua (9).
    rb, cb = pos[boundary]
    bL = axes[pos[boundary - 1][0]][pos[boundary - 1][1]].get_position()
    bR = axes[rb][cb].get_position()
    xb = (bL.x1 + bR.x0) / 2
    line = plt.Line2D([xb, xb], [bR.y0 - 0.05, bR.y1 + 0.05],
                      transform=fig.transFigure,
                      color="#c0392b", lw=1.4, ls=(0, (4, 3)), zorder=9)
    fig.add_artist(line)
    fig.text(xb, bR.y1 + 0.085, "cat → dog\nboundary", ha="center", va="bottom",
             fontsize=8.5, color="#c0392b", fontweight="bold", linespacing=0.9)

    out_png = IMG_DIR / "pets_cat_dog_path.png"
    out_pdf = IMG_DIR / "pets_cat_dog_path.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")


if __name__ == "__main__":
    main()
