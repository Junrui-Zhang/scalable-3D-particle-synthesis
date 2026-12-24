"""Unified publication figure style for Computers and Geotechnics (Elsevier / cas-sc).

Design contract (1:1 true scale in Overleaf LaTeX, NO width scaling required):
  - Manuscript class: cas-sc.cls (paperwidth=192 mm, hmargin=13.7 mm -> textwidth=164.6 mm)
  - Body text: 10 pt (STIXGeneral); Captions & LaTeX subfloats (a)(b)(c): 9 pt
  - Elsevier / Computers and Geotechnics artwork spec:
      * Single column :  90 mm (3.543 in)
      * 1.5 column    : 140 mm (5.512 in)
      * Full width    : 164 mm (6.457 in) [exact 1:1 fit inside cas-sc textwidth 164.6 mm]
  - All figures are saved at their EXACT canvas figsize (without bbox_inches="tight"
    rescaling), so 1 pt in matplotlib equals exactly 1 pt in Overleaf LaTeX when inserted
    via plain \\includegraphics{figs/<name>.pdf}.
  - Fonts:
      * Figure interior (axes, ticks, legends, annotations, colorbars): Sans-serif
        (Arial / Helvetica / Liberation Sans) at 7.5-8.5 pt
      * Subfigure labels (a), (b), (c): Serif (Times New Roman / Liberation Serif),
        regular weight, 9.0 pt (matching cas-sc subfloat labels)
  - Canonical group display names (synchronized across all figures):
      * sphere  -> "Spherical particle"
      * real    -> "Realistic particle"
      * virtual -> "Simulated particle"
"""
import matplotlib
from matplotlib import cm, font_manager as fm
from matplotlib.colors import ListedColormap
import numpy as np

MM_TO_IN = 1.0 / 25.4

# Truncated turbo colormap with bright azure blue at zero displacement (avoids near-black bottom)
COLLAPSE_DISP_CMAP = ListedColormap(
    cm.turbo(np.linspace(0.16, 0.93, 256)), name="turbo_light_base"
)

# Physical canvas widths (mm) for 1:1 insertion in Overleaf cas-sc template
WIDTH_SINGLE_MM = 90.0   # Elsevier single-column width (3.543 in)
WIDTH_1P5_MM = 140.0     # Elsevier 1.5-column width (5.512 in)
WIDTH_FULL_MM = 164.0    # Full cas-sc textwidth (164.6 mm -> 6.457 in)

# 1:1 true-scale font sizes (pt) matching cas-sc (10 pt body, 9 pt caption/subfloat)
FONT_SUBFIG_PT = 9.0     # (a), (b), (c) in Times New Roman / Liberation Serif
FONT_LABEL_PT = 8.5      # Axis labels, colorbar labels, panel annotations (theta_r, L98, a_c)
FONT_TICK_PT = 7.5       # Axis tick labels and colorbar ticks
FONT_LEGEND_PT = 7.5     # Legend labels

# Canonical particle-group naming and visual encoding
GROUP_ORDER = ("sphere", "real", "virtual")
GROUP_STYLE = {
    "sphere": {
        "name": "Spherical particle",
        "short_2line": "Spherical\nparticle",
        "color": "#E64B35",
        "marker": "^",
        "ls": "--",
    },
    "real": {
        "name": "Realistic particle",
        "short_2line": "Realistic\nparticle",
        "color": "#222222",
        "marker": "s",
        "ls": "-",
    },
    "virtual": {
        "name": "Simulated particle",
        "short_2line": "Simulated\nparticle",
        "color": "#3C5488",
        "marker": "o",
        "ls": "-.",
    },
}


def _pick_installed_font(candidates, fallback):
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return fallback


SANS_FONT = _pick_installed_font(
    ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "DejaVu Sans",
)
SERIF_FONT = _pick_installed_font(
    ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
    "DejaVu Serif",
)


def mm_to_in(w_mm, h_mm):
    """Convert (width_mm, height_mm) to matplotlib figsize in inches."""
    return (w_mm * MM_TO_IN, h_mm * MM_TO_IN)


def apply_pub_style():
    """Apply unified Computers and Geotechnics 1:1 publication matplotlib rcParams."""
    matplotlib.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        # Embed TrueType fonts cleanly as vector outlines/glyphs (not Type 3 bitmaps)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Font families
        "font.family": "sans-serif",
        "font.sans-serif": [SANS_FONT, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.serif": [SERIF_FONT, "Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
        "font.size": FONT_LABEL_PT,
        # Sans-serif math text (italic variables, upright numbers/units)
        "mathtext.fontset": "custom",
        "mathtext.rm": SANS_FONT,
        "mathtext.it": f"{SANS_FONT}:italic",
        "mathtext.bf": f"{SANS_FONT}:bold",
        "mathtext.sf": SANS_FONT,
        "mathtext.cal": SANS_FONT,
        "mathtext.default": "it",
        # Axes & ticks styling (matching manuscript Figs. 5-12)
        "axes.linewidth": 0.7,
        "axes.labelsize": FONT_LABEL_PT,
        "axes.titlesize": FONT_LABEL_PT,
        "xtick.labelsize": FONT_TICK_PT,
        "ytick.labelsize": FONT_TICK_PT,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": FONT_LEGEND_PT,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.fancybox": False,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.4,
    })


def serif_label_kwargs(fontsize=FONT_SUBFIG_PT):
    """Keyword arguments for (a), (b), (c) subfigure labels in Times New Roman."""
    return {
        "fontfamily": "serif",
        "fontname": SERIF_FONT,
        "fontsize": fontsize,
        "fontweight": "normal",
    }


def crop_images_uniform(img_dict, pad_px=4, white_thresh=250):
    """Tightly crop pure-white margins using the UNION bounding box across all images.

    Using the union bounding box guarantees every panel keeps the exact same physical
    scale and alignment while eliminating wasted PyVista screenshot whitespace.
    """
    y0_all, y1_all, x0_all, x1_all = None, None, None, None
    for img in img_dict.values():
        rgb = img[..., :3]
        mask = np.any(rgb < white_thresh, axis=-1)
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0_all = y0 if y0_all is None else min(y0_all, y0)
        y1_all = y1 if y1_all is None else max(y1_all, y1)
        x0_all = x0 if x0_all is None else min(x0_all, x0)
        x1_all = x1 if x1_all is None else max(x1_all, x1)

    if y0_all is None:
        return img_dict

    sample = next(iter(img_dict.values()))
    H, W = sample.shape[:2]
    y0 = max(0, y0_all - pad_px)
    y1 = min(H, y1_all + pad_px)
    x0 = max(0, x0_all - pad_px)
    x1 = min(W, x1_all + pad_px)
    return {k: v[y0:y1, x0:x1] for k, v in img_dict.items()}
