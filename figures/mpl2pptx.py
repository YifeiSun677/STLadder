"""Export a matplotlib figure to an editable .pptx: one slide the size of the figure, every element a native shape.

    from mpl2pptx import save_pptx
    save_pptx(fig, 'fig2_v6.pptx')

How it maps:
  straight 2-point paths (axes, ticks, reference lines, IQR bars) -> line connectors (dashes kept)
  axis-aligned rectangles (bars, tiles)                           -> rectangles
  round markers                                                   -> ovals
  other paths                                                     -> freeform shapes
  text                                                            -> text boxes (font, size, bold, colour, rotation)
Each axes becomes one group (ungroup in PowerPoint to edit single pieces). White backgrounds are skipped.
Text is centred on the position matplotlib computed, so a small font-metric difference in PowerPoint does not
shift it sideways. Images (imshow) are not exported.
"""
import math

import numpy as np
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import RendererAgg
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

EMU_PT = 12700


def _rgb(c):
    r, g, b = (int(round(255 * v)) for v in c[:3])
    return RGBColor(r, g, b)


def _is_white(c):
    return c is not None and all(v > .995 for v in c[:3])


class _PptxRenderer(RendererBase):
    def __init__(self, fig, slide):
        super().__init__()
        self.W, self.H = fig.get_size_inches() * 72          # display units = points at dpi 72
        self._agg = RendererAgg(int(self.W), int(self.H), 72)
        self.stack = [slide.shapes]
        self.groups = []

    # -- metrics, delegated to Agg so the layout matches the PNG/PDF
    def flipy(self):
        return False                       # text positions arrive y-up, like the path coordinates

    def get_canvas_width_height(self):
        return self.W, self.H

    def points_to_pixels(self, points):
        return points

    def get_text_width_height_descent(self, s, prop, ismath):
        return self._agg.get_text_width_height_descent(s, prop, ismath)

    def option_image_nocomposite(self):
        return True

    def get_image_magnification(self):
        return 4.0                                       # rasters (colour bars, imshow) at 4 x 72 = 288 dpi

    def draw_image(self, gc, x, y, im, transform=None):
        """Images (colour bars, imshow) become pictures; (x, y) is the lower-left corner in points."""
        import io
        from PIL import Image
        h, w = im.shape[:2]
        mag = self.get_image_magnification()
        buf = io.BytesIO()
        Image.fromarray(np.asarray(im)[::-1]).save(buf, format='PNG')   # rows arrive bottom-up
        buf.seek(0)
        l, t = self._e(x, y + h / mag)
        self.stack[-1].add_picture(buf, l, t, Emu(int(w / mag * EMU_PT)), Emu(int(h / mag * EMU_PT)))

    # -- one group per axes
    def open_group(self, s, gid=None):
        if s == 'axes':
            g = self.stack[-1].add_group_shape()
            self.groups.append(g)
            self.stack.append(g.shapes)

    def close_group(self, s):
        if s == 'axes':
            self.stack.pop()

    # -- helpers
    def _e(self, x, y):
        return Emu(int(round(x * EMU_PT))), Emu(int(round((self.H - y) * EMU_PT)))

    def _style_line(self, line, gc):
        lw = gc.get_linewidth()
        if lw <= 0:
            line.fill.background()
            return
        line.width = Pt(lw)
        line.color.rgb = _rgb(gc.get_rgb())
        if gc.get_dashes()[1]:
            line.dash_style = MSO_LINE_DASH_STYLE.DASH

    def _fill(self, shp, face):
        if face is None or (len(face) > 3 and face[3] == 0):
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = _rgb(face)
            a = face[3] if len(face) > 3 else 1
            if a < .999:                                     # transparency (e.g. fill_between alpha)
                clr = shp.fill._xPr.find(qn('a:solidFill'))[0]
                el = clr.makeelement(qn('a:alpha'), {'val': str(int(round(a * 100000)))})
                clr.append(el)

    def _outside_clip(self, pts, gc):
        cr = gc.get_clip_rectangle()
        if cr is None:
            return False
        x0, y0, x1, y1 = cr.extents
        return (pts[:, 0].max() < x0 - .5 or pts[:, 0].min() > x1 + .5 or
                pts[:, 1].max() < y0 - .5 or pts[:, 1].min() > y1 + .5)

    def _poly(self, gc, pts, face, closed):
        pts = np.asarray(pts, float)
        if len(pts) < 2 or self._outside_clip(pts, gc):
            return
        stroke = gc.get_linewidth() > 0 and (len(gc.get_rgb()) < 4 or gc.get_rgb()[3] > 0)
        if face is not None and len(face) > 3 and face[3] == 0:
            face = None
        if face is None and not stroke:
            return
        if _is_white(face) and not stroke and len(pts) >= 4:
            xs, ys = pts[:, 0], pts[:, 1]
            if xs.max() - xs.min() > .9 * self.W and ys.max() - ys.min() > .9 * self.H:
                return                                     # figure background
            if face is not None:
                pass
        shapes = self.stack[-1]
        uniq = pts[:-1] if closed and np.allclose(pts[0], pts[-1]) else pts
        # straight line
        if face is None and len(uniq) == 2:
            (x1, y1), (x2, y2) = uniq
            c = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *self._e(x1, y1), *self._e(x2, y2))
            st = c._element.find(qn('p:style'))            # default connector style adds a theme shadow
            if st is not None:
                c._element.remove(st)
            self._style_line(c.line, gc)
            return
        # axis-aligned rectangle
        if closed and len(uniq) == 4:
            xs, ys = sorted(set(np.round(uniq[:, 0], 3))), sorted(set(np.round(uniq[:, 1], 3)))
            if len(xs) == 2 and len(ys) == 2:
                if _is_white(face) and not stroke:
                    return                                 # axes background
                l, t = self._e(xs[0], ys[1])
                r = shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, Emu(int((xs[1] - xs[0]) * EMU_PT)),
                                     Emu(int((ys[1] - ys[0]) * EMU_PT)))
                self._fill(r, face)
                self._style_line(r.line, gc) if stroke else r.line.fill.background()
                r.shadow.inherit = False
                return
        # freeform
        x0, y0 = self._e(*uniq[0])
        fb = shapes.build_freeform(x0, y0, scale=1.0)
        fb.add_line_segments([self._e(*p) for p in uniq[1:]], close=closed)
        f = fb.convert_to_shape()
        self._fill(f, face if closed else None)
        self._style_line(f.line, gc) if stroke else f.line.fill.background()
        f.shadow.inherit = False

    # -- drawing
    def draw_path(self, gc, path, transform, rgbFace=None):
        for poly in path.to_polygons(transform, closed_only=False):
            closed = len(poly) > 2 and np.allclose(poly[0], poly[-1])
            self._poly(gc, poly, rgbFace if closed else None, closed)

    def draw_markers(self, gc, marker_path, marker_trans, path, trans, rgbFace=None):
        mpts = marker_trans.transform(marker_path.vertices)
        # a true round marker is built from Bezier curves; a single-path collection (e.g. a fill_between band) is
        # also drawn through draw_markers, and must stay a polygon
        codes = marker_path.codes
        round_ = codes is not None and (codes == marker_path.CURVE4).any()
        for x, y in trans.transform(path.vertices):
            if round_:
                w = mpts[:, 0].max() - mpts[:, 0].min()
                h = mpts[:, 1].max() - mpts[:, 1].min()
                l, t = self._e(x + mpts[:, 0].min(), y + mpts[:, 1].max())
                o = self.stack[-1].add_shape(MSO_SHAPE.OVAL, l, t, Emu(int(w * EMU_PT)), Emu(int(h * EMU_PT)))
                self._fill(o, rgbFace)
                self._style_line(o.line, gc) if gc.get_linewidth() > 0 else o.line.fill.background()
                o.shadow.inherit = False
            else:
                for poly in marker_path.to_polygons(marker_trans + _translate(x, y), closed_only=False):
                    closed = len(poly) > 2 and np.allclose(poly[0], poly[-1])
                    self._poly(gc, poly, rgbFace if closed else None, closed)

    def draw_text(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        if not s.strip():
            return
        w, h, d = self.get_text_width_height_descent(s, prop, ismath)
        th = math.radians(angle)
        # (x, y) is the left end of the baseline; centre of the unrotated box, rotated by the text angle
        lx, ly = w / 2, h / 2 - d
        cx = x + lx * math.cos(th) - ly * math.sin(th)
        cy = y + lx * math.sin(th) + ly * math.cos(th)
        size = prop.get_size_in_points()
        bw, bh = w + 2, max(h, size * 1.2)
        l, t = self._e(cx - bw / 2, cy + bh / 2)
        tb = self.stack[-1].add_textbox(l, t, Emu(int(bw * EMU_PT)), Emu(int(bh * EMU_PT)))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = s
        f = r.font
        f.name = prop.get_name()
        f.size = Pt(size)
        f.bold = prop.get_weight() in ('bold', 'heavy', 'black', 'semibold', 'demibold') or \
            (isinstance(prop.get_weight(), (int, float)) and prop.get_weight() >= 600)
        f.italic = prop.get_style() in ('italic', 'oblique')
        f.color.rgb = _rgb(gc.get_rgb())
        if angle:
            tb.rotation = -angle


def _translate(x, y):
    from matplotlib.transforms import Affine2D
    return Affine2D().translate(x, y)


def save_pptx(fig, path, theme=None):
    """Write fig to path as a one-slide editable pptx. theme: optional callable(path) run after saving."""
    old_dpi = fig.dpi
    fig.set_dpi(72)
    prs = Presentation()
    W, H = fig.get_size_inches()
    prs.slide_width, prs.slide_height = Emu(int(W * 914400)), Emu(int(H * 914400))
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rend = _PptxRenderer(fig, slide)
    # python-pptx rescans the whole slide for a free shape id, and refits a group's bounds, on every added shape:
    # quadratic for figures with thousands of marks (spatial maps). Use a counter and refit each group once.
    from pptx.shapes import shapetree
    counter = {'id': 100}

    def next_id(self):
        counter['id'] += 1
        return counter['id']
    from pptx.oxml.shapes import groupshape as oxml_group
    saved = (shapetree._BaseShapes._next_shape_id, shapetree.GroupShapes._recalculate_extents,
             oxml_group.CT_GroupShape._next_shape_id)
    shapetree._BaseShapes._next_shape_id = property(next_id)
    oxml_group.CT_GroupShape._next_shape_id = property(next_id)
    shapetree.GroupShapes._recalculate_extents = lambda self: None
    try:
        fig.draw(rend)
    finally:
        (shapetree._BaseShapes._next_shape_id, shapetree.GroupShapes._recalculate_extents,
         oxml_group.CT_GroupShape._next_shape_id) = saved
    for g in rend.groups:                                   # drop empty groups, refit the rest once
        if len(g.shapes) == 0:
            g._element.getparent().remove(g._element)
        else:
            g._element.recalculate_extents()
    prs.save(path)
    fig.set_dpi(old_dpi)
    if theme:
        theme(path)
    return path
