"""figstyle: a small matplotlib toolkit for clean, journal-ready multi-panel figures.

Every position is in millimetres from the figure's top-left corner, so a figure is laid out at its printed size.

    import figstyle as fs
    fs.apply()
    fig = fs.figure(170, 110)                    # full page width, 110 mm tall
    fs.letter(fig, 2, 2, 'a')
    ax = fs.axes(fig, 14, 8, 40, 30)             # x, y, width, height in mm
    ...
    fs.save(fig, 'output/fig1')                  # PNG (300 dpi), PDF, SVG + checks

Only numpy, pandas and matplotlib are needed; openpyxl for an .xlsx source-data workbook.
"""
from itertools import combinations
from pathlib import Path
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

MM = 1 / 25.4                                   # inches per mm

# ---------------------------------------------------------------- type scale (pt): use only these
LETTER, TITLE, LABEL, SMALL, TINY = 8.0, 7.0, 6.5, 5.8, 5.2
TIERS = (LETTER, TITLE, LABEL, SMALL, TINY)

# ---------------------------------------------------------------- neutrals
INK = '#30343B'          # all text, axes and outlines
GREY = '#797F88'         # secondary text, schematic outlines
REF = '#8A9099'          # reference lines (zero, baseline): dashed, behind the data
REF_LW = .6
TRACK = '#D5D9DF'        # "other / training / inactive" fills, heatmap cell edges
BAND = '#F3F4F6'         # the light ground of a flowchart
EMPTY = '#C3C8CF'        # axes of an empty slot (data still to come)

# ---------------------------------------------------------------- colour
# One categorical variable (e.g. method or model) gets one colour, kept in every figure of the paper.
# FILL shades are for bars, ramps and lines; MARK shades are for names written in colour and single-colour dots,
# chosen to be told apart at a glance. Cool palette, blue as the main tone.
FILL = ['#1F5FA8', '#1A9E8F', '#62B3E4', '#9A5AA6', '#3E8A57', '#3A3C8F']
MARK = ['#1F4E9E', '#119C8C', '#3FA7E6', '#C04E9F', '#8AB22A', '#51298C']
ACCENT = '#DE5A44'       # one warm accent: the thing that is new, planted or highlighted
CORAL, CORAL_PALE = '#E17772', '#F7DCDA'
PLUS, MINUS = '#A93B36', '#DE7F78'           # two states of one quantity (deep and light coral)
LAVENDER_INK = '#6A52A3'                     # a second highlighted family
# Series that stand for roles, not categories (before / after / reference / measured)
BEFORE, AFTER, NEW, MEASURED = '#4F6E9C', '#C8902F', '#DE5A44', '#4A4F57'

# Colour maps
DIVERGING = LinearSegmentedColormap.from_list('fs_div', [BEFORE, '#FFFFFF', NEW])
CORAL_SEQ = LinearSegmentedColormap.from_list('fs_coral', ['#F9E3E2', '#EFA9A5', '#DC635E', '#9E3A36'])
LAVENDER_SEQ = LinearSegmentedColormap.from_list('fs_lav', ['#EFEBF7', '#C6B8E2', '#8A70C0', '#54397F'])
# Binned correlation scale: grey below 0, coral above 0 (bins make differences visible)
CORR_BOUNDS = [-1, -.4, -.2, 0, .2, .4, .6, .8, 1]
CORR_CMAP = ListedColormap(['#6E757E', '#A9AFB6', '#DADDE1', '#FCEDEB', '#F3BDB7', '#E5847C', '#C9534C', '#8E2F2B'])

# A second variable inside one colour: marker shape (hollow), never another hue.
SHAPES = ['o', 's', '^', 'D', 'v', 'p']
SHAPE_SCALE = {'D': .78, 'p': .9}            # a diamond and a pentagon read larger at the same size

_SANS = ['Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans']
_FONT_DIRS = [Path('/mnt/c/Windows/Fonts'), Path('C:/Windows/Fonts'), Path('/Library/Fonts'),
              Path('/System/Library/Fonts/Supplemental'), Path.home() / 'Library/Fonts', Path.home() / '.fonts']


# ---------------------------------------------------------------- theme
def apply():
    """Set the theme: Arial (or the closest sans available), 7-pt text, thin dark axes without top/right spines,
    no grid, no legend frame, fonts embedded as TrueType in PDF and kept as text in SVG."""
    for d in _FONT_DIRS:
        for name in ('arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf', 'Arial.ttf', 'Arial Bold.ttf'):
            if (d / name).exists():
                font_manager.fontManager.addfont(str(d / name))
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in _SANS if f in have), 'DejaVu Sans')
    if family != 'Arial':
        print(f'figstyle: Arial not found, using {family}', file=sys.stderr)
    plt.rcParams.update({
        'font.family': [family], 'font.size': TITLE, 'text.color': INK,
        'mathtext.fontset': 'custom', 'mathtext.rm': family, 'mathtext.it': f'{family}:italic',
        'mathtext.bf': f'{family}:bold', 'mathtext.cal': family,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'axes.labelpad': 3.0, 'axes.labelsize': TITLE,
        'axes.linewidth': .6, 'axes.titlesize': TITLE, 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.grid': False, 'axes.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.prop_cycle': plt.cycler('color', FILL),
        'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': LABEL, 'ytick.labelsize': LABEL,
        'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.width': .5, 'ytick.major.width': .5,
        'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'lines.linewidth': 1.15, 'lines.markersize': 3.3,
        'legend.fontsize': LABEL, 'legend.frameon': False, 'legend.handlelength': 1.3,
        'legend.handletextpad': .45, 'legend.columnspacing': 1.1,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 300, 'savefig.facecolor': 'white', 'axes.unicode_minus': True,
    })


# ---------------------------------------------------------------- millimetre layout (origin top left)
def figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def _size(fig):
    return fig.get_size_inches() / MM


def axes(fig, x, y, w, h, **kw):
    """Data axes whose box starts x mm from the left and y mm from the top."""
    W, H = _size(fig)
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def canvas(fig, x, y, w, h):
    """A drawing area in mm (y grows downward) for schematics, keys and tables; no axes shown."""
    ax = axes(fig, x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis('off')
    return ax


def text(fig, x, y, s, size=LABEL, **kw):
    W, H = _size(fig)
    return fig.text(x / W, 1 - y / H, s, fontsize=size, **kw)


def letter(fig, x, y, s):
    """Panel letter: 8 pt bold, lower case, top-left aligned at (x, y)."""
    return text(fig, x, y, s, size=LETTER, fontweight='bold', va='top', ha='left')


def hline(fig, x0, x1, y, color=INK, lw=.5, **kw):
    W, H = _size(fig)
    fig.add_artist(plt.Line2D([x0 / W, x1 / W], [1 - y / H] * 2, color=color, lw=lw, **kw))


def vline(fig, x, y0, y1, color=INK, lw=.5, **kw):
    W, H = _size(fig)
    fig.add_artist(plt.Line2D([x / W] * 2, [1 - y0 / H, 1 - y1 / H], color=color, lw=lw, **kw))


def text_width(fig, s, size=LABEL):
    """Printed width of a string in mm (to size name columns and keys to their content)."""
    t = fig.text(0, 0, s, fontsize=size)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / MM
    t.remove()
    return w


def grid(x0, width, n, gap):
    """Left edges and the common width of n equal columns spanning `width` mm with `gap` mm between them."""
    w = (width - (n - 1) * gap) / n
    return [x0 + i * (w + gap) for i in range(n)], w


def group_title(fig, x0, x1, y, s, color=INK, rule=True):
    """A small plain title centred over columns x0..x1, with a thin rule under it."""
    text(fig, (x0 + x1) / 2, y, s, size=TITLE, ha='center', va='bottom', color=color)
    if rule:
        hline(fig, x0, x1, y + .9, color=INK, lw=.5)


def bracket_labels(fig, rows, outer=None, x=4.0):
    """Two-tier y labels in the left margin: `outer` (quantity) rotated in the outer tier, the sub-row names in the
    inner tier, joined by a thin bracket. rows: [(y_top, y_bottom, name), ...] in mm."""
    bx, ix = x + 3.8, x + 6.0
    for y0, y1, name in rows:
        text(fig, ix + (1.2 if '\n' in name else 0), (y0 + y1) / 2, name, size=LABEL, rotation=90,
             ha='center', va='center', linespacing=1.05)
    top, bottom = rows[0][0], rows[-1][1]
    vline(fig, bx, top, bottom)
    hline(fig, bx, bx + .8, top); hline(fig, bx, bx + .8, bottom)
    if outer:
        text(fig, x, (top + bottom) / 2, outer, size=TITLE, rotation=90, ha='center', va='center', linespacing=1.1)


# ---------------------------------------------------------------- colour helpers
def mix(colour, other, a):
    """colour moved a fraction a toward other (e.g. mix(c, 'white', .3) is a lighter c)."""
    return tuple((1 - a) * np.array(to_rgb(colour)) + a * np.array(to_rgb(other)))


def ramp(colour, k, n):
    """Shade k of n steps within one hue, lightest first: an ordered second variable (levels, doses, time)."""
    t = k / max(n - 1, 1)
    return mix(colour, 'white', .55 * (1 - 2 * t)) if t <= .5 else mix(colour, 'black', .45 * (2 * t - 1))


def recede(colour, a=.25):
    """A lighter version for bars that sit behind markers."""
    return mix(colour, 'white', a)


# ---------------------------------------------------------------- marks
def hollow(ax, x, y, colour, shape='o', ms=2.4, z=4, mew=.8):
    """Hollow marker: a single replicate / fold / unit. Shape tells replicates apart, colour is the category."""
    ax.plot(x, y, ls='none', marker=shape, ms=ms * SHAPE_SCALE.get(shape, 1), mfc='white', mec=colour, mew=mew,
            zorder=z)


def filled(ax, x, y, colour, shape='o', ms=2.4, z=4.5):
    ax.plot(x, y, ls='none', marker=shape, ms=ms * SHAPE_SCALE.get(shape, 1), mfc=colour,
            mec=mix(colour, 'black', .25), mew=.5, zorder=z)


def replicate_lines(ax, xs, ys_by_rep, colour, ms=2.2, line_tint=.45, shades=None):
    """Each replicate as a thin line in the category colour (lightened) with hollow markers on top, one shape per
    replicate. ys_by_rep: list of y arrays. shades: optional marker edge colour per x (e.g. a ramp)."""
    for r, ys in enumerate(ys_by_rep):
        ax.plot(xs, ys, color=mix(colour, 'white', line_tint), lw=.5, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys)):
            hollow(ax, x, y, shades[i] if shades else colour, SHAPES[r % len(SHAPES)], ms=ms)


def mean_dash(ax, x, y, colour, half=.32, lw=1.1):
    """The mean over replicates: a short dash in the category's darkest shade, above lines, below markers."""
    ax.plot([x - half, x + half], [y, y], color=mix(colour, 'black', .45), lw=lw, solid_capstyle='butt', zorder=3.5)


def ref_line(ax, y=None, x=None):
    """Dashed grey reference (zero, baseline), behind the data. Label it once in the figure, or in the legend."""
    kw = dict(color=REF, lw=REF_LW, ls=(0, (3, 2)), zorder=1)
    if y is not None:
        ax.axhline(y, **kw)
    if x is not None:
        ax.axvline(x, **kw)


def not_run(ax, x, y=None, ms=3.0):
    """A small grey x on the axis line for a run that was not done or failed."""
    y = ax.get_ylim()[0] if y is None else y
    ax.plot(x, y, ls='none', marker='x', ms=ms, mew=.7, color=GREY, zorder=5, clip_on=False)


def step_arrow(ax, p0, p1, colour, lw=.7, head=4):
    """A change from p0 to p1 (before -> after) as a thin arrow."""
    ax.annotate('', p1, p0, zorder=3, arrowprops=dict(arrowstyle='-|>', lw=lw, color=colour, shrinkA=1.5,
                                                      shrinkB=1.5, mutation_scale=head))


def empty_slot(ax, xticks=None, xlabels=None):
    """A slot for data still to come: light grey axes and the same ticks; never remove the slot."""
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(EMPTY)
    ax.tick_params(colors=EMPTY, labelcolor=GREY)
    if xticks is not None:
        ax.set_xticks(xticks, xlabels if xlabels is not None else [])


def blank(ax):
    """A combination that does not apply: no axes at all (mark the column title with a dagger, explain once)."""
    ax.axis('off')


# ---------------------------------------------------------------- axes
def shared_ylim(axes_by_key, values_by_key, ref=None, nbins=3, labelled=None, pad=.1):
    """One y range for a row of small panels. A panel whose own data would stretch the shared range 1.75-fold or
    more gets its own range; then every panel shows its tick labels, so equal heights are not misread as equal
    values. labelled: keys that show the shared range's labels (default: the first)."""
    keys = list(axes_by_key)
    spans = {}
    for k in keys:
        v = list(np.ravel(values_by_key[k])) + ([ref] if ref is not None else [])
        v = [x for x in v if np.isfinite(x)]
        spans[k] = (min(v), max(v))

    def union(ks):
        return min(spans[k][0] for k in ks), max(spans[k][1] for k in ks)

    own = []
    while len(keys) - len(own) > 2:
        rest = [k for k in keys if k not in own]
        big = max(rest, key=lambda j: np.subtract(*union([k for k in rest if k != j])))
        lo, hi = union(rest)
        lo2, hi2 = union([k for k in rest if k != big])
        if hi - lo < 1.75 * (hi2 - lo2):
            break
        own.append(big)
    shared = union([k for k in keys if k not in own])
    labelled = set(keys) if own else set(labelled or keys[:1])
    for k in keys:
        lo, hi = spans[k] if k in own else shared
        p = pad * (hi - lo or 1)
        ax = axes_by_key[k]
        ax.set_ylim(lo - p, hi + p)
        loc = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
        ax.yaxis.set_major_locator(loc)
        ticks = loc.tick_values(lo - p, hi + p)
        dec = next(d for d in range(4) if np.allclose(np.round(ticks, d), ticks))
        ax.yaxis.set_major_formatter(f'{{x:.{dec}f}}')
        ax.tick_params(axis='y', labelleft=k in labelled or k in own)
    return own


def category_axis(ax, labels, show=True, rotation=45):
    """Categories on x: rotated names anchored at the tick, shown only on the last row of a block."""
    ax.set_xlim(-.6, len(labels) - .4)
    ax.set_xticks(range(len(labels)), labels if show else [], rotation=rotation,
                  ha='right' if rotation else 'center', rotation_mode='anchor')
    ax.tick_params(axis='x', length=1.5, labelsize=SMALL, pad=1)


# ---------------------------------------------------------------- tables and heatmaps (drawn on a canvas)
def heat_cell(ax, x, y, w, h, colour, value=None, deep=False, gap=.3, size=SMALL):
    """One heatmap tile on a canvas, with an optional printed value (white on the deepest shades)."""
    ax.add_patch(Rectangle((x, y), w - gap, h - gap, fc=colour, ec='none'))
    if value is not None:
        ax.text(x + (w - gap) / 2, y + (h - gap) / 2, value, fontsize=size, ha='center', va='center',
                color='white' if deep else INK)


def fmt(v, d=2):
    """A number with a true minus sign."""
    return f'{v:.{d}f}'.replace('-', '\u2212')


def colour_bar(fig, x, y, h, cmap, lim, ticks, labels=None, title=None, w=1.2, norm=None):
    """A thin vertical colour bar without tick dashes (they read as minus signs), labels on the right, title
    above."""
    cb = axes(fig, x, y, w, h)
    if norm is None:
        cb.imshow(np.linspace(*lim, 256)[:, None], cmap=cmap, aspect='auto', origin='lower',
                  extent=(0, 1, lim[0], lim[1]), vmin=lim[0], vmax=lim[1])
    else:
        z = np.linspace(*lim, 512)
        cb.imshow(z[:, None], cmap=cmap, norm=norm, aspect='auto', origin='lower', extent=(0, 1, lim[0], lim[1]))
    cb.set_xticks([])
    cb.yaxis.tick_right()
    cb.set_yticks(ticks, labels if labels is not None else [fmt(t, 0 if float(t).is_integer() else 1)
                                                              for t in ticks])
    cb.tick_params(axis='y', labelsize=SMALL, length=0, pad=1)
    for s in cb.spines.values():
        s.set_visible(False)
    if title:
        text(fig, x + w / 2, y - 1.6, title, size=SMALL, ha='center', va='bottom', linespacing=.9)
    return cb


# ---------------------------------------------------------------- schematics (on a canvas)
def card(ax, x, y, w, h, title=None, fc='white', ls='-', ec=GREY, radius=1.2):
    """A white box with a thin grey outline, small radius, bold title inside; the flowchart unit."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}', fc=fc, ec=ec,
                                lw=.65, ls=ls, zorder=1))
    if title:
        ax.text(x + w / 2, y + 1.4, title, fontsize=TITLE, fontweight='bold', ha='center', va='top', zorder=2)


def band(ax, x, y, w, h):
    """The light grey rounded ground that holds a flowchart."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2', fc=BAND, ec='none', zorder=0))


def arrow(ax, p0, p1, colour=INK, lw=.8, head=7):
    """A dark flow arrow between schematic parts."""
    ax.annotate('', p1, p0, arrowprops=dict(arrowstyle='-|>', lw=lw, color=colour, shrinkA=0, shrinkB=0,
                                            mutation_scale=head), zorder=3)


# ---------------------------------------------------------------- keys
def key_row(fig, x, y, items, size=SMALL, gap=2.6):
    """A one-line key. items: [(draw, name)], where draw(ax, cx, cy) draws the glyph on a mm canvas.
    Returns the right end in mm. Put a key on a panel's title line or in free space, never as a framed box."""
    ax = canvas(fig, x, y - 1.5, 160, 3.0)
    xx = 0.
    for draw, name in items:
        draw(ax, xx + 1.0, 1.5)
        xx += 2.6
        ax.text(xx, 1.5, name, fontsize=size, ha='left', va='center')
        xx += text_width(fig, name, size) + gap
    return x + xx


def glyph_marker(colour, shape='o', hollow_=True, ms=2.4):
    def draw(ax, cx, cy):
        (hollow if hollow_ else filled)(ax, cx, cy, colour, shape, ms=ms)
    return draw


def glyph_box(fc, ec=None):
    def draw(ax, cx, cy):
        ax.add_patch(Rectangle((cx - .9, cy - .9), 1.8, 1.8, fc=fc, ec=ec or fc, lw=.6))
    return draw


def glyph_dash(colour):
    def draw(ax, cx, cy):
        ax.plot([cx - 1, cx + 1], [cy, cy], color=colour, lw=1.1, solid_capstyle='butt')
    return draw


# ---------------------------------------------------------------- source data
def write_source_data(tables, path, notes=None):
    """One sheet per panel with every value drawn. tables: {panel: DataFrame}; notes: {panel: text} written above
    the table (what is shown, n, units, source). Draw the figure from these same tables."""
    import pandas as pd
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for panel, df in tables.items():
            head = [[f'Panel {panel}'], [(notes or {}).get(panel, '')], [], ['DATA TABLE']]
            pd.DataFrame(head).to_excel(xw, sheet_name=str(panel)[:31], header=False, index=False)
            df.to_excel(xw, sheet_name=str(panel)[:31], startrow=len(head), index=False)


# ---------------------------------------------------------------- save and check
def save(fig, stem, formats=('png', 'pdf', 'svg'), dpi=300, check=True):
    """Write the figure at its exact size (no bbox cropping) and run the checks."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(f'{stem}.{ext}', dpi=dpi)
    if check:
        report(fig, stem if 'pdf' in formats else None)


def text_sizes(fig):
    """Font sizes in use (pt) with a count each, for visible non-empty text."""
    out = {}
    for t in _texts(fig):
        s = round(t.get_fontsize(), 2)
        out[s] = out.get(s, 0) + 1
    return dict(sorted(out.items()))


def _texts(fig):
    """Visible, non-empty texts as drawn: figure texts, axes texts, titles, axis labels, tick labels in view."""
    fig.canvas.draw()
    found = list(fig.texts)
    for leg in fig.legends:
        found += leg.get_texts()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        found += ax.texts
        if ax.get_legend():
            found += ax.get_legend().get_texts()
        if ax.axison:
            found += [ax.title, ax.xaxis.label, ax.yaxis.label]
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(axis.get_view_interval())
                span = (hi - lo) * 1e-6
                for tk in axis.get_major_ticks():
                    if lo - span <= tk.get_loc() <= hi + span:
                        found += [tk.label1, tk.label2]
    return [t for t in found if t.get_visible() and t.get_text().strip()]


def _corners(t, r):
    """The four corners (px) of a text's box, rotated with the text."""
    b = t.get_window_extent(r)
    rot = t.get_rotation() % 180
    if rot == 0:
        return np.array([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]])
    t.set_rotation(0)
    b0 = t.get_window_extent(r)
    t.set_rotation(rot)
    a = np.deg2rad(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [b0.width / 2, b0.height / 2]
    return half @ R.T + [(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]


def _intersect(p, q, tol):
    """Separating-axis test of two convex quadrilaterals, shrunk by tol px."""
    for poly in (p, q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / (np.hypot(*e) or 1)
            a, b = p @ n, q @ n
            if min(a.max(), b.max()) - max(a.min(), b.min()) <= tol:
                return False
    return True


def overlaps(fig, tol=.2):
    """Pairs of texts that overlap by more than tol mm (rotation respected), and texts outside the figure."""
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text().replace('\n', ' '), _corners(t, r)) for t in _texts(fig)]
    px = tol * fig.dpi * MM
    W, H = fig.bbox.width, fig.bbox.height
    hits = [(a, b) for (a, pa), (b, pb) in combinations(boxes, 2) if _intersect(pa, pb, px)]
    out = [s for s, c in boxes if c[:, 0].min() < -px or c[:, 1].min() < -px or c[:, 0].max() > W + px
           or c[:, 1].max() > H + px]
    return hits, out


def report(fig, stem=None):
    """Print the checks: sizes outside the type scale, overlapping or clipped text, embedded fonts in the PDF."""
    W, H = _size(fig)
    print(f'figure {W:.1f} x {H:.1f} mm')
    sizes = text_sizes(fig)
    off = {s: n for s, n in sizes.items() if s not in TIERS}
    print('text sizes (pt: count):', sizes, '| outside the scale:', off or 'none')
    hits, out = overlaps(fig)
    print(f'overlapping text pairs: {len(hits)}', *[f'  "{a}"  <->  "{b}"' for a, b in hits[:30]], sep='\n')
    if out:
        print('text outside the figure:', out)
    if stem is not None and Path(f'{stem}.pdf').exists():
        pdf = Path(f'{stem}.pdf').read_bytes()
        n2, n3 = len(re.findall(rb'/FontFile2', pdf)), len(re.findall(rb'/Subtype\s*/Type3', pdf))
        print(f'PDF fonts: {n2} embedded TrueType, {n3} Type 3', '(ok)' if n2 and not n3 else '(CHECK)')
