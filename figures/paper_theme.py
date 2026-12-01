"""Shared paper theme: pink + blue-purple. Used by every figure builder.

In .pptx files these are written into the PowerPoint *theme*, so they show up
as the swatches in PowerPoint's colour picker (Theme Colors row) and every
shape refers to them by slot. Change a value here, rebuild, and the whole
figure recolours.
"""
import zipfile, shutil, re, tempfile
from pathlib import Path

FONT = "Arial"

# slot -> hex (no '#')
PALETTE = {
    "dk1": "2B2D3A",      # main text (near-black, slight indigo)
    "lt1": "FFFFFF",
    "dk2": "6E7083",      # secondary text, axis labels
    "lt2": "F3F2F8",      # very light neutral
    "accent1": "D9608A",  # PINK        - held-out / test / highlight
    "accent2": "6C68CC",  # BLUE-PURPLE - train / main series
    "accent3": "3E3A8C",  # deep indigo - emphasis, dark text on light fills
    "accent4": "EFA3BE",  # soft pink   - secondary pink series
    "accent5": "A7A4E6",  # lavender    - secondary purple series
    "accent6": "9A9CAD",  # cool grey   - arrows, neutral, "other"
    "hlink": "6C68CC",
    "folHlink": "3E3A8C",
}

# matplotlib-friendly names (same colours)
PINK, PURPLE, INDIGO = "#" + PALETTE["accent1"], "#" + PALETTE["accent2"], "#" + PALETTE["accent3"]
PINK_SOFT, LAVENDER, GREY = "#" + PALETTE["accent4"], "#" + PALETTE["accent5"], "#" + PALETTE["accent6"]
INK, MUTED = "#" + PALETTE["dk1"], "#" + PALETTE["dk2"]


def apply_pptx_theme(pptx_path, name="Paper pink-purple"):
    """Rewrite the colour scheme + fonts of a saved .pptx's theme in place."""
    pptx_path = Path(pptx_path)
    tmp = Path(tempfile.mkdtemp()) / pptx_path.name
    with zipfile.ZipFile(pptx_path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if re.match(r"ppt/theme/theme\d+\.xml$", item.filename):
                xml = data.decode("utf8")
                for slot, hexv in PALETTE.items():
                    xml = re.sub(
                        rf"(<a:{slot}>)(.*?)(</a:{slot}>)",
                        rf'\1<a:srgbClr val="{hexv}"/>\3', xml, count=1, flags=re.S)
                xml = re.sub(r'(<a:clrScheme name=")[^"]*', rf"\1{name}", xml, count=1)
                xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*',
                             rf"\1{FONT}", xml)
                data = xml.encode("utf8")
            zout.writestr(item, data)
    shutil.move(tmp, pptx_path)


# ---- fixed per-model colours (used in every figure) ----------------------
# Ordered by encoder family, as in paper_figure_plan.md.
MODEL_ORDER = ["HisToGene", "Hist2ST", "ST-Net", "DeepPT", "BLEEP",
               "TRIPLEX", "Path2Space", "STFlow"]
MODEL_COLORS = {
    "HisToGene":  "#C79A1E",  # mustard
    "Hist2ST":    "#E07B39",  # orange
    "ST-Net":     "#D9608A",  # pink
    "DeepPT":     "#B0479A",  # magenta-plum
    "BLEEP":      "#8A5BC4",  # violet
    "TRIPLEX":    "#4C7BD0",  # cornflower blue
    "Path2Space": "#2E9493",  # teal
    "STFlow":     "#3E3A8C",  # deep indigo
}
# Baselines: greys, darker for higher rungs of the ladder.
BASELINE_COLORS = {
    "Train mean":    "#C4C5CF",
    "Region mean":   "#A2A4B2",
    "Ridge (local)": "#7A7C8C",
    "Ridge (context)": "#4A4C5A",
}
# Encoder families: a lavender ramp, light = no pretraining, dark = strongest.
ENCODER_FAMILY_COLORS = {
    "From scratch":               "#E6E4F7",
    "ImageNet":                   "#CBC8EF",
    "Histology-pretrained":       "#A9A5E3",
    "Pathology foundation model": "#7F7BD3",
}

# Breast-cancer subtypes (Fig 1, reused in Fig 5A). One ramp, pink -> blue-purple -> indigo, ordered
# by molecular distance from the HER2+ training cohort: HER2-enriched (ER-) closest, then HER2+ with
# ER (luminal), luminal B (proliferative, sometimes HER2+), luminal A, and TNBC/basal furthest.
SUBTYPE_ORDER = ["HER2+", "HER2-non-luminal", "HER2-luminal", "Luminal B", "Luminal A", "TNBC / Basal"]
SUBTYPE_COLORS = {
    "HER2+":            "#D9608A",
    "HER2-non-luminal": "#D9608A",
    "HER2-luminal":     "#BE5CB0",
    "Luminal B":        "#9361C8",
    "Luminal A":        "#6C68CC",
    "TNBC / Basal":     "#3E3A8C",
}
