"""Unified publication figure style for Computers and Geotechnics (Elsevier / cas-sc).

Design contract (1:1 true scale in Overleaf LaTeX, NO width scaling required):
  - Manuscript class: cas-sc.cls (paperwidth=192 mm, hmargin=13.7 mm -> textwidth=164.6 mm = 6.48 in)
  - Body text: 10 pt (STIXGeneral); Captions & LaTeX subfloats (a)(b)(c): 9 pt
  - Matched to existing manuscript Figs. 5-8 (3.0 x 2.2 in single plots, 7 pt sans-serif):
      * Single 2D plot            : 3.00 x 2.20 in ( 76.2 x 55.9 mm) -> two fit side-by-side in 6.48 in
      * Deposition 3D columns     : 3.20 x 2.20 in ( 81.3 x 55.9 mm)
      * Collapse 3D slopes        : 6.40 x 1.45 in (162.6 x 36.8 mm)
      * Contact fabric 3D roses   : 5.40 x 1.80 in (137.2 x 45.7 mm)
      * Combined Fig. 14          : 6.40 x 1.90 in (162.6 x 48.3 mm)
      * Convergence history (2x2) : 6.00 x 3.80 in (152.4 x 96.5 mm)
      * Multi-seed bars (2x3)     : 6.20 x 3.60 in (157.5 x 91.4 mm)
  - All figures are saved at their EXACT canvas figsize (without bbox_inches="tight"
    rescaling), so 1 pt in matplotlib equals exactly 1 pt in Overleaf LaTeX when inserted
    via plain \\includegraphics{figs/<name>.pdf}.
  - Fonts:
      * Figure interior (axes, ticks, legends, annotations, colorbars): Sans-serif
        (Arial / Helvetica / Liberation Sans) at 7.0-7.5 pt
      * Subfigure labels (a), (b), (c): Serif (Times New Roman / Liberation Serif),
        regular weight, 9.0 pt (matching cas-sc subfloat labels)
  - Canonical group display names (synchronized across all figures):
      * sphere  -> "Spherical particle"
      * real    -> "Realistic particle"
      * virtual -> "Generated particle"
"""
import matplotlib
from matplotlib import cm, font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np

MM_TO_IN = 1.0 / 25.4

# Truncated turbo colormap with bright azure blue at zero displacement (avoids near-black bottom)
COLLAPSE_DISP_CMAP = ListedColormap(
    cm.turbo(np.linspace(0.16, 0.93, 256)), name="turbo_light_base"
)

# NPG Coolwarm colormap for 3D contact fabric (harmonizes with Fig. 4, 10, 11 & NPG curves)
FABRIC_CMAP = LinearSegmentedColormap.from_list(
    "npg_coolwarm", ["#3C5488", "#6C8EBF", "#E9EEF5", "#F39B7F", "#E64B35"], N=256
)

# Compact manuscript-matched canvas sizes (inches) for 1:1 Overleaf insertion
FIGSIZE_SINGLE = (3.0, 2.2)        # 76.2 x 55.9 mm (matches manuscript Figs. 5-8)
FIGSIZE_SCHEMATIC = (3.0, 2.2)     # 76.2 x 55.9 mm (standalone DEM setup schematic)
FIGSIZE_DEPOSITION = (6.0, 2.2)    # 152.4 x 55.9 mm (3 columns (a)-(c) + setup schematic (d))
FIGSIZE_COLLAPSE = (6.4, 1.45)     # 162.6 x 36.8 mm (full cas-sc textwidth)
FIGSIZE_FABRIC = (5.4, 1.8)        # 137.2 x 45.7 mm
FIGSIZE_COMBINED = (6.4, 1.9)      # 162.6 x 48.3 mm (full cas-sc textwidth)
FIGSIZE_CONVERGENCE = (6.0, 3.8)   # 152.4 x 96.5 mm
FIGSIZE_MULTISEED_BAR = (6.2, 3.6) # 157.5 x 91.4 mm

# 1:1 true-scale font sizes (pt) matching manuscript Figs. 5-8 (7 pt) & cas-sc subfloat (9 pt)
FONT_SUBFIG_PT = 9.0     # (a), (b), (c) in Times New Roman / Liberation Serif
FONT_LABEL_PT = 7.5      # Axis labels, colorbar labels, panel annotations (theta_r, L98)
FONT_TICK_PT = 7.0       # Axis tick labels and colorbar ticks
FONT_LEGEND_PT = 7.0     # Legend labels

# Canonical particle-group naming and ggsci (NPG) visual encoding
# Matches manuscript Fig. 11: Realistic = #3C5488 (solid), Generated = #E64B35 (dashed),
# plus Spherical = #00A087 (ggsci NPG teal-green, dash-dot).
GROUP_ORDER = ("sphere", "real", "virtual")
GROUP_STYLE = {
    "sphere": {
        "name": "Spherical particle",
        "short_2line": "Spherical\nparticle",
        "color": "#00A087",
        "marker": "^",
        "ls": "-.",
    },
    "real": {
        "name": "Realistic particle",
        "short_2line": "Realistic\nparticle",
        "color": "#3C5488",
        "marker": "s",
        "ls": "-",
    },
    "virtual": {
        "name": "Generated particle",
        "short_2line": "Generated\nparticle",
        "color": "#E64B35",
        "marker": "o",
        "ls": "--",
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
        "axes.linewidth": 0.65,
        "axes.labelsize": FONT_LABEL_PT,
        "axes.titlesize": FONT_LABEL_PT,
        "xtick.labelsize": FONT_TICK_PT,
        "ytick.labelsize": FONT_TICK_PT,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": FONT_LEGEND_PT,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.fancybox": False,
        "grid.linewidth": 0.45,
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
