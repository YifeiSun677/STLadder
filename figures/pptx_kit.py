"""Small python-pptx drawing helpers shared by figure builders."""
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from paper_theme import FONT


def rgb(hexstr):
    return RGBColor.from_string(hexstr.lstrip("#"))


def paint(colorformat, c):
    """c: '#RRGGBB' string, or (MSO_THEME_COLOR, brightness) tuple."""
    if isinstance(c, str):
        colorformat.rgb = rgb(c)
    else:
        slot, tint = c
        colorformat.theme_color = slot
        if tint:
            colorformat.brightness = tint


def shape(slide, kind, x, y, w, h, fill=None, line=None, lw=0.75, radius=None, name=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); paint(s.fill.fore_color, fill)
    if line is None:
        s.line.fill.background()
    else:
        paint(s.line.color, line); s.line.width = Pt(lw)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def text(slide, x, y, w, h, runs, size=8.5, color=None, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.MIDDLE, name=None, line_spacing=None):
    """runs: str, or list of (text, opts). A run whose text is '\\n' starts a new paragraph.
    opts: bold, size, color, font."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(runs, str):
        runs = [(runs, {})]
    p = tf.paragraphs[0]; p.alignment = align
    if line_spacing: p.line_spacing = line_spacing
    for t, o in runs:
        if t == "\n":
            p = tf.add_paragraph(); p.alignment = align
            if line_spacing: p.line_spacing = line_spacing
            continue
        r = p.add_run(); r.text = t
        f = r.font
        f.name = o.get("font", FONT); f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", False)
        f.italic = o.get("italic", False)
        if o.get("base"):                      # sub/superscript: -25000 / 30000
            r._r.get_or_add_rPr().set("baseline", str(o["base"]))
        c = o.get("color", color)
        if c is not None:
            paint(f.color, c)
    if name:
        tb.name = name
    return tb


def line(slide, x1, y1, x2, y2, color, lw=0.75, arrow=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                   Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    paint(c.line.color, color); c.line.width = Pt(lw)
    ln = c.line._get_or_add_ln()
    if arrow:
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    ln.addnext(ln.makeelement(qn("a:effectLst"), {}))   # no theme shadow on lines
    if name:
        c.name = name
    return c


def group(slide, shapes, name):
    """Group already-placed shapes so they move together in PowerPoint."""
    g = slide.shapes.add_group_shape(shapes)
    g.name = name
    return g
