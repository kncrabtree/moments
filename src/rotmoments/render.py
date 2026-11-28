"""Molecule renderer geometry (numpy only): views, scenes, labels and layouts.

A view is a rotation matrix R whose rows are the screen x, screen y and
toward-viewer unit vectors written in the principal-axis frame, with det R = +1
(no view is a mirror image). Screen coordinates are pas_coords @ R.T: columns
0 and 1 are drawn and column 2 is depth, larger meaning nearer the viewer. The
projection is orthographic, so lengths in the screen plane are true angstrom
and one scale serves every panel of a figure. matplotlib is not imported here;
plot.py draws what this module computes.
"""
import re
from collections import namedtuple

import numpy as np

PLANE_VIEWS = {
    'ab': np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float),    # viewer on +c
    'ac': np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),   # viewer on -b
    'bc': np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float),    # viewer on +a
}
AXIS_NAMES = {'ab': ('a', 'b'), 'ac': ('a', 'c'), 'bc': ('b', 'c')}

BALL_FRACTION = 0.25        # ball radius as a fraction of the vdW radius
STICK_RADIUS = 0.085        # angstrom
SHADE_LAYERS = 9            # discs of the layered sphere shading
PAD = 0.35                  # angstrom of margin around the drawn atoms
LABEL_PAD = 0.55            # extra margin that holds labels placed beside the balls
MIN_AXIS_ANGLE = 20.0       # degrees: the automatic oblique view keeps this far from a, b and c
SPOKE_LABEL_OFFSETS = (0.22, 0.42, 0.62)   # angstrom candidates between a spoke's + end and its label
#the 3D direction the light comes from (screen x right, y up, z toward the viewer): upper left,
#in front of the molecule. LIGHT is its screen projection, the offset direction of ball highlights
LIGHT3 = np.array([-0.45, 0.55, 0.70]) / np.linalg.norm([-0.45, 0.55, 0.70])
LIGHT = LIGHT3[:2]
COINCIDENT_TOL = 0.12       # angstrom: atoms closer than this in projection share a label

OVERLAYS = ('principal', 'axis', 'rho', 'com', 'angles')
DEFAULT_OVERLAYS = ('principal', 'axis', 'rho')
LABEL_MODES = ('auto', 'all', 'inside', 'none')
LAYOUTS = ('row', 'grid', 'separate')
SHADINGS = ('flat', 'layers', 'highlight')
#lw: overlay line width, edge: outline width of balls and sticks (points)
PRESETS = {
    'single': dict(width=3.37, font=7.0, lw=0.9, edge=0.3),
    'double': dict(width=7.0, font=8.0, lw=1.1, edge=0.4),
    'screen': dict(width=11.0, font=11.0, lw=1.6, edge=0.6),
}
EDGE_DARKEN = 0.45          # outline color = this fraction of the fill color
ROW_MIN_ASPECT = 0.12       # the default row layout becomes the grid when its tallest panel is
                            # shorter than this fraction of the figure width
FORCE_LABEL_COST = 24.0     # an atom unlabeled in every panel is labeled in its cheapest panel only
                            # when that placement costs at most this much
OVERLAY_REACH = 1.0         # overlay lines are computed this many panel spans beyond the limits
MIN_LABEL_FONT = 6.0        # points: smallest label size; crowded labels are dropped instead
LABEL_DROP_COST = 1.0       # a label whose best placement costs more is dropped from the panel


def parse_overlays(spec):
    """Overlay names from a comma-separated string or an iterable; 'none' is the empty tuple."""
    if isinstance(spec, str):
        spec = [x.strip() for x in spec.split(',') if x.strip()]
    names = tuple(spec)
    if names == ('none',):
        return ()
    bad = [x for x in names if x not in OVERLAYS]
    if bad:
        raise ValueError(f'unknown overlay {bad[0]!r}; choose from {", ".join(OVERLAYS)} or none')
    return names


def check_preset(preset):
    if preset not in PRESETS:
        raise ValueError(f'unknown plot preset {preset!r}; choose from {", ".join(PRESETS)}')
    return PRESETS[preset]


# --------------------------------------------------------------------- views
def _rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def view_from_direction(n):
    """View with the viewer on direction n (principal axes). Screen x is the
    projection of a, or of b when a is within 10 degrees of n; y = n x x."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    for e in (np.eye(3)[0], np.eye(3)[1]):
        x = e - (e @ n) * n
        if np.linalg.norm(x) > np.sin(np.radians(10)):
            break
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(n, x), n])


def oblique_view(azim=-30.0, elev=25.0, base='ab'):
    """The base plane view turned by azim about screen y, then elev about screen x (degrees)."""
    return _rx(np.radians(elev)) @ _ry(np.radians(azim)) @ PLANE_VIEWS[base]


def plane_name(R):
    """'ab', 'ac' or 'bc' when R is that plane view, else None."""
    for name, P in PLANE_VIEWS.items():
        if np.allclose(R, P, atol=1e-12):
            return name
    return None


def auto_view(pcoords, radii, bonds, min_axis_angle=MIN_AXIS_ANGLE, ngrid=4000):
    """View that minimizes projected overlap of nonbonded atoms and foreshortening
    of bonds, at least min_axis_angle degrees from every principal axis.

    The search is a deterministic Fibonacci grid of viewing directions over the
    c >= 0 hemisphere (n and -n project alike), scored by
    sum_nonbonded max(0, 1.3 - d_proj/(r_i+r_j))^2 + 2 sum_bonded max(0, 0.6 - d_proj/L)^2.
    It uses only the principal-axis geometry and pair-symmetric terms, so atom
    order and input orientation do not enter; scores are rounded before the
    argmin so round-off cannot reorder ties, and tied scores go to the direction
    farthest from all three axes (smallest largest component)."""
    k = np.arange(ngrid) + 0.5
    phi = np.arccos(1 - 2 * k / ngrid)
    th = np.pi * (1 + 5 ** 0.5) * k
    dirs = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    dirs = dirs[dirs[:, 2] >= 0]
    dirs = dirs[np.all(np.abs(dirs) <= np.cos(np.radians(min_axis_angle)), axis=1)]
    iu = np.triu_indices(len(pcoords), 1)
    bonded = np.asarray(bonds)[iu]
    diff = (pcoords[:, None, :] - pcoords[None, :, :])[iu]
    length = np.linalg.norm(diff, axis=1)
    rsum = (radii[:, None] + radii[None, :])[iu]
    proj = np.sqrt(np.maximum(length[None, :] ** 2 - (dirs @ diff.T) ** 2, 0))
    over = np.where(~bonded, np.maximum(0, 1.3 - proj / rsum), 0) ** 2
    fore = np.where(bonded, np.maximum(0, 0.6 - proj / length), 0) ** 2
    score = np.round(over.sum(1) + 2 * fore.sum(1), 10)
    near = np.round(np.abs(dirs).max(1), 10)
    return view_from_direction(dirs[np.lexsort((near, score))[0]])


# ------------------------------------------------------------------ the scene
def bond_matrix(atoms, distance_matrix):
    """Boolean matrix of plotted bonds: distance below the larger vdW radius."""
    vdw = np.asarray([x.vdw for x in atoms])
    bonds = distance_matrix < np.maximum(vdw[None, :], vdw[:, None])
    np.fill_diagonal(bonds, False)
    return bonds


def scene_arrays(result, ball_fraction=BALL_FRACTION):
    """(pcoords, radii, colors, bonds) of a Result: principal-axis coordinates, ball radii,
    element colors and the plotted-bond matrix."""
    radii = np.array([a.vdw for a in result.atoms]) * ball_fraction
    colors = [a.color for a in result.atoms]
    return (np.asarray(result.pas_coords, float), radii, colors,
            bond_matrix(result.atoms, result.distance_matrix))


class Scene:
    """Atoms and half-bonds of one view in screen coordinates. symbols (optional)
    are the element symbols, used to tell bonds between atoms of one element.

    A bond is two half-bonds, one per end atom, each a stick that leaves ball i
    at p_i + sqrt(r_i^2 - rho_s^2) u (rho_s = STICK_RADIUS) and ends at the
    midpoint of the visible stick between the two balls' surfaces, so each color
    has equal visible length when the balls differ in size. Bonds whose balls
    touch (the two exit offsets sum to at least the length) are skipped.

    Painter's order sorts balls and half-bonds by depth, a half-bond by the mean
    depth of its ends. A half-bond leaving ball i toward the viewer sorts after
    ball i and before the nearer ball j; away from the viewer, after j and
    before i. Balls at a fraction of the vdW radius do not interpenetrate in
    real molecules, so the order is exact for every ball and its own bonds."""

    def __init__(self, pcoords, radii, colors, bonds, R, symbols=None):
        self.R = np.asarray(R, float)
        self.s = np.asarray(pcoords, float) @ self.R.T
        self.r = np.asarray(radii, float)
        self.colors = list(colors)
        self.symbols = None if symbols is None else list(symbols)
        iu, ju = np.nonzero(np.triu(np.asarray(bonds, bool), 1))
        self.bonds = list(zip(iu.tolist(), ju.tolist()))
        d = self.s[ju] - self.s[iu]
        length = np.linalg.norm(d, axis=1)
        u = d / length[:, None]
        e = np.sqrt(np.maximum(self.r ** 2 - STICK_RADIUS ** 2, 0))
        ei, ej = e[iu], e[ju]
        ok = ei + ej < length
        iu, ju, u, ei, ej = iu[ok], ju[ok], u[ok], ei[ok], ej[ok]
        si = self.s[iu] + ei[:, None] * u
        sj = self.s[ju] - ej[:, None] * u
        mid = 0.5 * (si + sj)
        #half-bond h: owner atom, start, end
        self.hb_atom = np.concatenate([iu, ju])
        self.hb_start = np.concatenate([si, sj])
        self.hb_end = np.concatenate([mid, mid])
        n = len(self.s)
        depth = np.concatenate([self.s[:, 2], 0.5 * (self.hb_start[:, 2] + self.hb_end[:, 2])])
        #entries 0..n-1 are balls, n.. are half-bonds
        self.order = np.argsort(depth, kind='stable')
        self.natoms = n

    def hidden(self, pts):
        """Boolean mask of screen points (x, y, depth) behind a ball or a stick."""
        pts = np.asarray(pts, float)
        dx = pts[:, None, 0] - self.s[None, :, 0]
        dy = pts[:, None, 1] - self.s[None, :, 1]
        d2 = dx ** 2 + dy ** 2
        r2 = self.r[None, :] ** 2
        front = self.s[None, :, 2] + np.sqrt(np.maximum(r2 - d2, 0))
        hid = np.any((d2 < r2) & (pts[:, None, 2] < front - 1e-9), axis=1)
        if len(self.hb_atom):
            a, b = self.hb_start, self.hb_end
            ab = b[:, :2] - a[:, :2]
            l2 = np.maximum((ab ** 2).sum(1), 1e-12)
            rel = pts[:, None, :2] - a[None, :, :2]
            t = np.clip((rel * ab[None]).sum(2) / l2[None], 0, 1)
            foot = rel - t[:, :, None] * ab[None]
            dist = np.sqrt((foot ** 2).sum(2))
            depth = a[None, :, 2] + t * (b[:, 2] - a[:, 2])[None] \
                + np.sqrt(np.maximum(STICK_RADIUS ** 2 - dist ** 2, 0))
            hid |= np.any((dist < STICK_RADIUS) & (pts[:, None, 2] < depth - 1e-9), axis=1)
        return hid

    def extent(self, pad):
        """(lo, hi) of the screen x and y of the balls, padded."""
        xy = self.s[:, :2]
        return (xy - self.r[:, None]).min(0) - pad, (xy + self.r[:, None]).max(0) + pad


def stick_shine(p, q):
    """Lit-side offset of the stick p-q, both (x, y, depth) screen points of the 3D axis.
    Returns (n, shine): the unit screen normal n of the stick and the offset of the stripe
    center from the stick axis in units of the stick radius, as a 2D vector. With t the unit
    3D axis and Lp = L3 - (L3.t) t the light component perpendicular to it, the lit line of the
    cylinder lies along Lp/|Lp|; its screen offset is that vector's component along n, so the
    result does not depend on which end is p or on the sign of n, and varies continuously with
    the stick direction. A stick along the light has no lit side (shine = 0). None for a stick
    along the view direction, which is hidden end-on."""
    d = np.asarray(q, float) - np.asarray(p, float)
    ln = np.linalg.norm(d)
    if ln < 1e-9 or np.hypot(d[0], d[1]) < 1e-9 * ln:
        return None
    t = d / ln
    n = np.array([-t[1], t[0]]) / np.hypot(t[0], t[1])
    lp = LIGHT3 - (LIGHT3 @ t) * t
    norm = np.linalg.norm(lp)
    if norm < 1e-9:
        return n, np.zeros(2)
    s = (lp[:2] @ n) / norm
    return n, s * n


def principal_spokes(scene, pcoords, radii):
    """Spokes through the center of mass along a, b and c, for views that show no frame.
    Returns (ends, labels): ends (3, 2, 3) are the -end and +end of each spoke in screen
    coordinates with depth, labels (3, len(SPOKE_LABEL_OFFSETS), 2) the candidate label
    positions beyond the + ends."""
    ends = np.empty((3, 2, 3))
    for k in range(3):
        ext = max(np.abs(pcoords[:, k]).max() + radii.max() + 0.4, 1.2)
        ends[k, 0] = scene.R[:, k] * -ext
        ends[k, 1] = scene.R[:, k] * ext
    away = ends[:, 1, :2] - ends[:, 0, :2]
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    offs = np.array(SPOKE_LABEL_OFFSETS)
    return ends, ends[:, 1, None, :2] + offs[None, :, None] * away[:, None, :]


def spoke_extent(scene, pcoords, radii, pad):
    """(lo, hi) of the screen balls and the spokes of a frameless view, with room for the
    farthest candidate label position."""
    lo, hi = scene.extent(pad)
    ends, lab = principal_spokes(scene, pcoords, radii)
    for k in range(3):
        for p in (ends[k, 0, :2], ends[k, 1, :2]):
            lo = np.minimum(lo, p - 0.45)
            hi = np.maximum(hi, p + 0.45)
        lo = np.minimum(lo, lab[k, -1] - 0.2)
        hi = np.maximum(hi, lab[k, -1] + 0.2)
    return lo, hi


def spoke_labels(scene, ends, candidates, k, fontsize, xlim, ylim):
    """Choose a position for each spoke label among its candidates (screen angstrom): the one
    whose box (an em-wide, 1.05 em tall estimate in points, k points per angstrom) overlaps
    the fewest balls and sticks, leaves the axes least and clashes least with the other spoke
    labels already chosen, the nearest candidate winning ties. Returns (positions (3, 2) in
    angstrom, boxes [(center, w, h)] in points) for the placement of the atom labels."""
    w = h = fontsize * 1.05
    probe = np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0, 0]]) * [w, h]
    xy, rad = scene.s[:, :2] * k, scene.r * k
    sa, sb = scene.hb_start[:, :2] * k, scene.hb_end[:, :2] * k
    sab = sb - sa
    sl2 = np.maximum((sab ** 2).sum(1), 1e-9)
    lo, hi = np.array([xlim[0], ylim[0]]) * k, np.array([xlim[1], ylim[1]]) * k
    pos, boxes = np.empty((3, 2)), []
    for a in range(3):
        c = candidates[a] * k                                            # (m, 2)
        pts = c[:, None, :] + probe[None]                                # (m, 5, 2)
        cost = W_BALL * (np.linalg.norm(pts[:, :, None] - xy[None, None], axis=3) < rad + 0.5).sum((1, 2))
        if len(sa):
            rel = pts[:, :, None] - sa[None, None]
            t = np.clip((rel * sab).sum(3) / sl2, 0, 1)
            dist = np.linalg.norm(rel - t[..., None] * sab, axis=3)
            cost = cost + W_STICK * (dist < STICK_RADIUS * k + 0.5).sum((1, 2))
        for bc, bw, bh in boxes:
            ox = np.maximum(0, np.minimum(c[:, 0] + w / 2, bc[0] + bw / 2) - np.maximum(c[:, 0] - w / 2, bc[0] - bw / 2))
            oy = np.maximum(0, np.minimum(c[:, 1] + h / 2, bc[1] + bh / 2) - np.maximum(c[:, 1] - h / 2, bc[1] - bh / 2))
            cost = cost + W_LABEL * ox * oy / (w * h)
        outside = np.any(c - [w / 2, h / 2] < lo, axis=1) | np.any(c + [w / 2, h / 2] > hi, axis=1)
        cost = cost + W_OUT * outside
        best = int(np.argmin(np.round(cost, 9)))
        pos[a] = candidates[a][best]
        boxes.append((c[best], w, h))
    return pos, boxes


def _clip(scene, point, direction, xlim, ylim):
    """Screen point p, screen direction u and the parameter range [tmin, tmax] of the line
    inside the panel limits; None when the line misses the panel or runs along the view
    direction (then it is a point, p with u = 0)."""
    p = scene.R @ np.asarray(point, float)
    u = scene.R @ (np.asarray(direction, float) / np.linalg.norm(direction))
    if np.linalg.norm(u[:2]) < 1e-9:
        return p, u, None, None
    tmin, tmax = -1e3, 1e3
    for k, (lo, hi) in enumerate((xlim, ylim)):
        if abs(u[k]) < 1e-12:
            if not lo <= p[k] <= hi:
                return None
            continue
        t1, t2 = sorted(((lo - p[k]) / u[k], (hi - p[k]) / u[k]))
        tmin, tmax = max(tmin, t1), min(tmax, t2)
    return (p, u, tmin, tmax) if tmax > tmin else None


def clip_segment(scene, point, direction, xlim, ylim):
    """Endpoints (2, 2) of the line inside the panel limits, or None if it misses the panel
    or runs along the view direction."""
    c = _clip(scene, point, direction, xlim, ylim)
    if c is None or c[2] is None:
        return None
    p, u, tmin, tmax = c
    return np.array([p[:2] + tmin * u[:2], p[:2] + tmax * u[:2]])


def line_runs(scene, point, direction, xlim, ylim, step=0.01):
    """Infinite line (principal-axis point and direction) clipped to the panel limits, sampled
    every step angstrom and cut into runs of constant visibility. Returns a list of
    (xy (n, 2), hidden) runs, [] for a line that misses the panel, and a single one-point run
    for a line along the view direction."""
    c = _clip(scene, point, direction, xlim, ylim)
    if c is None:
        return []
    p, u, tmin, tmax = c
    if tmin is None:
        inside = xlim[0] <= p[0] <= xlim[1] and ylim[0] <= p[1] <= ylim[1]
        return [(p[None, :2], False)] if inside else []
    t = np.arange(tmin, tmax + step, step)
    pts = p[None, :] + t[:, None] * u[None, :]
    hid = scene.hidden(pts)
    edges = np.flatnonzero(np.diff(hid.astype(int))) + 1
    return [(pts[run, :2], bool(hid[run[0]])) for run in np.split(np.arange(len(t)), edges) if len(run) >= 2]


def tick_bins(inches, labelsize):
    """Largest number of tick intervals of an axis `inches` long that keeps tick labels of
    `labelsize` points about three label heights apart; at least 2."""
    return max(2, int(inches * 72 / (3 * labelsize)))


def widen(xlim, ylim, reach=OVERLAY_REACH):
    """Panel limits widened by reach spans on every side. Overlay lines are computed over this
    extent and clipped by the axes, so they survive a later change of the axis limits."""
    (x0, x1), (y0, y1) = xlim, ylim
    dx, dy = reach * (x1 - x0), reach * (y1 - y0)
    return (x0 - dx, x1 + dx), (y0 - dy, y1 + dy)


# --------------------------------------------------------------------- labels
def atom_label(atom, index, base=0):
    """Element and index: C0, H3. The mass number is a mathtext superscript only for an isotope
    that is not the most abundant ($^{13}$C1); 2H and 3H are D and T."""
    idx = index + base
    if atom.mass_number == atom.element_dict['default']:
        return f'{atom.symbol}{idx}'
    if atom.symbol == 'H' and atom.mass_number in (2, 3):
        return f'{"D" if atom.mass_number == 2 else "T"}{idx}'
    return f'$^{{{atom.mass_number}}}${atom.symbol}{idx}'


def label_groups(scene, texts, tol=COINCIDENT_TOL):
    """Atoms that coincide in projection (within tol) share one label, joined in index order
    ('H5/H6'). Returns [(lead, members, text)], the lead being the nearest atom of the group."""
    xy = scene.s[:, :2]
    near = np.linalg.norm(xy[:, None] - xy[None], axis=2) < tol
    used = np.zeros(len(xy), bool)
    out = []
    for i in np.argsort(-scene.s[:, 2], kind='stable'):
        if used[i]:
            continue
        members = np.flatnonzero(near[i] & ~used)
        used[members] = True
        out.append((int(i), tuple(int(j) for j in members), '/'.join(texts[j] for j in members)))
    return out


def text_width(text, fontsize):
    """Estimated width in points: 0.6 em per glyph (digits and letters of a sans face), 0.42 em
    per digit of a mathtext superscript."""
    plain = re.sub(r'\\[A-Za-z]+', 'x', text).replace('$', '').replace('{', '').replace('}', '').replace('/', '')
    sup = 0
    while '^' in plain:
        head, rest = plain.split('^', 1)
        digits = len(rest) - len(rest.lstrip('0123456789'))
        sup += digits
        plain = head + rest[digits:]
    return fontsize * (0.6 * (len(plain) + text.count('/') * 0.5) + 0.42 * sup)


LabelPlan = namedtuple('LabelPlan', 'lead members text offset cost')

_DIRS = np.array([[np.cos(t), np.sin(t)] for t in np.arange(8) * np.pi / 4])
_GX, _GY = np.meshgrid(np.linspace(-0.5, 0.5, 5), np.linspace(-0.5, 0.5, 3))
_PROBES = np.c_[_GX.ravel(), _GY.ravel()]          # probe points across a label box, in box units
_GAPS = (1.0, 4.0)                                 # points between ball edge and label box
# cost weights of one candidate label position
W_BALL, W_STICK, W_LABEL, W_LINE, W_OUT, W_AMBIG, W_SIDE, W_FAR = 3.0, 1.5, 90.0, 0.5, 40.0, 2.0, 1.0, 0.6


def place_labels(scene, groups, k, fontsize, xlim, ylim, lines=(), keep=None, fixed=()):
    """Greedy label placement in points (k points per angstrom).

    Each group tries 8 directions at 2 gaps beside its lead ball. The cost counts probe points
    of the label box that fall on balls (W_BALL each), sticks (W_STICK), overlay lines (W_LINE)
    or placed labels (W_LABEL times the overlapped fraction), leaving the axes (W_OUT), and
    ambiguity (another ball's edge about as near as the label's own, W_AMBIG), plus a mild
    preference for the side away from the lead's bonds and for the nearer gap. The returned
    cost is the collision part, which decides dropping. Crowded atoms go first because they
    have the fewest free directions. keep (set of leads) restricts which groups are placed.
    lines are (p0, p1) point pairs in points; xlim, ylim are in angstrom. fixed are (center,
    w, h) boxes in points already taken (spoke labels), avoided like placed labels. The chosen
    box is shifted to lie inside the axes, or centered when it is larger than them."""
    xy = scene.s[:, :2] * k
    rad = scene.r * k
    sa, sb = scene.hb_start[:, :2] * k, scene.hb_end[:, :2] * k
    sab = sb - sa
    sl2 = np.maximum((sab ** 2).sum(1), 1e-9)
    box_lo = np.array([xlim[0], ylim[0]]) * k
    box_hi = np.array([xlim[1], ylim[1]]) * k
    bonded = np.zeros((len(xy), 2))
    for a, b in scene.bonds:
        for i, j in ((a, b), (b, a)):
            v = xy[j] - xy[i]
            nv = np.linalg.norm(v)
            if nv > 1e-6:
                bonded[i] -= v / nv
    if keep is not None:
        groups = [g for g in groups if g[0] in keep]
    crowd = np.array([(np.linalg.norm(xy - xy[g[0]], axis=1) < 3 * rad[g[0]] + 2 * fontsize).sum()
                      for g in groups])
    gaps = np.array(_GAPS)
    placed = list(fixed)
    out = []
    for gi in np.argsort(-crowd, kind='stable'):
        lead, members, text = groups[gi]
        w, h = text_width(text, fontsize), fontsize * 1.05
        half = np.array([w, h]) / 2
        # candidate centers: (gap, direction) -> (2, 8, 2)
        off = rad[lead] + gaps[:, None] + (np.abs(_DIRS) * half).sum(1)[None, :]
        c = xy[lead] + off[:, :, None] * _DIRS[None]
        c = c.reshape(-1, 2)
        dirs = np.tile(_DIRS, (len(gaps), 1))
        far = np.repeat(gaps > _GAPS[0], len(_DIRS))
        pts = c[:, None, :] + _PROBES[None] * np.array([w, h])                     # (16, 15, 2)
        cost = W_BALL * (np.linalg.norm(pts[:, :, None] - xy[None, None], axis=3) < rad + 0.5).sum((1, 2))
        if len(sa):
            rel = pts[:, :, None] - sa[None, None]
            t = np.clip((rel * sab).sum(3) / sl2, 0, 1)
            dist = np.linalg.norm(rel - t[..., None] * sab, axis=3)
            cost = cost + W_STICK * (dist < STICK_RADIUS * k + 0.5).sum((1, 2))
        for p0, p1 in lines:
            pq = p1 - p0
            t = ((pts - p0) @ pq) / (pq @ pq)
            cost = cost + W_LINE * (np.linalg.norm(pts - (p0 + t[..., None] * pq), axis=2) < 1.5).sum(1)
        for lc, lw, lh in placed:
            ox = np.maximum(0, np.minimum(c[:, 0] + w / 2, lc[0] + lw / 2) - np.maximum(c[:, 0] - w / 2, lc[0] - lw / 2) + 1)
            oy = np.maximum(0, np.minimum(c[:, 1] + h / 2, lc[1] + lh / 2) - np.maximum(c[:, 1] - h / 2, lc[1] - lh / 2) + 1)
            cost = cost + W_LABEL * ox * oy / (w * h)
        outside = np.any(c - half < box_lo, axis=1) | np.any(c + half > box_hi, axis=1)
        cost = cost + W_OUT * outside
        gap_own = np.linalg.norm(c - xy[lead], axis=1) - rad[lead]
        other = np.linalg.norm(xy - xy[lead], axis=1) > COINCIDENT_TOL * k
        if other.any():
            gap_other = (np.linalg.norm(c[:, None] - xy[None], axis=2) - rad)[:, other].min(1)
            cost = cost + W_AMBIG * (gap_other < 1.25 * gap_own)
        clash = cost
        pref = bonded[lead]
        npref = np.linalg.norm(pref)
        score = clash + W_FAR * far
        if npref > 0.3:
            score = score + W_SIDE * (1 - dirs @ pref / npref)
        best = int(np.argmin(score))
        ctr = np.where(box_hi - box_lo >= 2 * half, np.clip(c[best], box_lo + half, box_hi - half),
                       0.5 * (box_lo + box_hi))
        placed.append((ctr, w, h))
        out.append(LabelPlan(lead, members, text, tuple(ctr - xy[lead]), float(clash[best])))
    return out


def select_labels(plans, natoms, drop_cost=LABEL_DROP_COST, force_cost=FORCE_LABEL_COST):
    """Per panel, the set of group leads to label: those whose placement costs at most
    drop_cost, plus, for every atom with no label in any panel, the group of the panel where
    that atom's placement is cheapest, unless even that costs more than force_cost (in a
    crowded molecule an atom may stay unlabeled)."""
    keep = [{p.lead for p in panel if p.cost <= drop_cost} for panel in plans]
    for atom in range(natoms):
        where = [(p.cost, n, p.lead) for n, panel in enumerate(plans) for p in panel if atom in p.members]
        if where and not any(lead in keep[n] for _, n, lead in where):
            cost, n, lead = min(where)
            if cost <= force_cost:
                keep[n].add(lead)
    return keep


def overlay_segments(scene, result, overlays=DEFAULT_OVERLAYS):
    """Long 2D segments of the drawn overlay lines, for label avoidance."""
    segs = []

    def add(p, u):
        p = (scene.R @ p)[:2]
        u = (scene.R @ u)[:2]
        if np.linalg.norm(u) > 1e-6:
            u = u / np.linalg.norm(u)
            segs.append((p - 50 * u, p + 50 * u))
    if 'principal' in overlays:
        for e in np.eye(3):
            add(np.zeros(3), e)
    for rot in result.rotors:
        if 'axis' in overlays:
            add(rot.axis_point, rot.axis)
        if 'rho' in overlays:
            add(np.zeros(3), rot.rho_direction)
    return segs


# -------------------------------------------------------------------- layouts
def legend_layout(groups, font, avail):
    """Column arrangement of a legend whose entries come in groups (one per rotor: axis, then
    rho). groups is a list of lists of label strings, font the size in points, avail the
    width in points. The widest arrangement that fits is chosen from: one column per group
    (a rotor's entries stacked); one row per rotor (axes in one column, rhos in the other);
    a single column. A legend with one group is one row, else one column. Returns
    (ncol, rows, order, width) with order the permutation of the flat entry sequence that
    fills matplotlib's column-major legend and width the estimated width in points."""
    flat = [t for g in groups for t in g]
    n, per = len(flat), len(groups[0])

    def width(cols):
        return sum(font * 3.0 + max(text_width(flat[i], font) for i in col) for col in cols) \
            + 1.2 * font * (len(cols) - 1)
    starts = [g * per for g in range(len(groups))]
    options = []
    if len(groups) > 1:
        options.append([[s + j for j in range(per)] for s in starts])
        if per == 2:
            options.append([starts, [s + 1 for s in starts]])
    elif per > 1:
        options.append([[i] for i in range(n)])
    options.append([list(range(n))])
    for cols in options:
        if width(cols) <= avail or cols is options[-1]:
            order = [i for col in cols for i in col]
            return len(cols), max(len(c) for c in cols), order, width(cols)


def margins(font, legend_rows, frame=True):
    """Figure margins in inches from the base font size (points): a text line is 1.2 em.
    With a frame, left holds the tick labels and the y label, the bottom holds the tick labels,
    the x label and the legend rows, and gap separates panels (room for the next panel's y
    label). Frameless panels need only a margin and a title line."""
    line = font * 1.2 / 72
    legend = 1.3 * line * legend_rows
    if frame:
        return dict(left=3.2 * line, right=0.5 * line, top=0.5 * line, bottom=2.6 * line + legend,
                    gap=3.2 * line, vgap=2.4 * line)
    return dict(left=0.5 * line, right=0.5 * line, top=1.5 * line, bottom=0.5 * line + legend,
                gap=0.5 * line, vgap=1.5 * line)


def fit_limits(lo, hi, width, height):
    """Limits about the center of (lo, hi), widened in one direction so that a box of
    width x height (any unit) has equal scale in x and y."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    if span[0] * height >= span[1] * width:
        span[1] = span[0] * height / width
    else:
        span[0] = span[1] * width / height
    mid = 0.5 * (lo + hi)
    return mid - span / 2, mid + span / 2


def row_layout(extents, width, m):
    """Panels in a row on one scale. extents: [(lo, hi)] per panel, in angstrom. Each panel is
    as wide and tall as its content; the boxes are centered in a common band. Returns
    (scale in inches per angstrom, figure height, rects (x0, y0, w, h) in inches, limits)."""
    ws = np.array([hi[0] - lo[0] for lo, hi in extents])
    hs = np.array([hi[1] - lo[1] for lo, hi in extents])
    scale = (width - m['left'] - m['right'] - m['gap'] * (len(extents) - 1)) / ws.sum()
    band = hs.max()
    fig_h = band * scale + m['top'] + m['bottom']
    rects, limits = [], []
    x = m['left']
    for (lo, hi), w, h in zip(extents, ws, hs):
        rects.append((x, m['bottom'] + 0.5 * (band - h) * scale, w * scale, h * scale))
        limits.append(((lo[0], hi[0]), (lo[1], hi[1])))
        x += w * scale + m['gap']
    return scale, fig_h, rects, limits


def grid_layout(ext_ab, ext_ac, ext_bc, width, m):
    """Third-angle layout: ab over ac (shared a), bc beside ac (shared c), the fourth cell
    free for the oblique view. The shared directions use the union of the two extents. The
    right column is as wide as the larger of the bc width and the ab height, so the fourth
    cell is at least as wide as tall. Returns (scale, figure height, rects for ab, ac, bc and
    the fourth cell, limits for ab, ac, bc)."""
    ax_lo = np.minimum(ext_ab[0][0], ext_ac[0][0])
    ax_hi = np.maximum(ext_ab[1][0], ext_ac[1][0])
    c_lo = min(ext_ac[0][1], ext_bc[0][1])
    c_hi = max(ext_ac[1][1], ext_bc[1][1])
    wa = ax_hi - ax_lo
    hb = ext_ab[1][1] - ext_ab[0][1]
    wb = ext_bc[1][0] - ext_bc[0][0]
    hc = c_hi - c_lo
    col2 = max(wb, hb)
    scale = (width - m['left'] - m['right'] - m['gap']) / (wa + col2)
    fig_h = (hb + hc) * scale + m['vgap'] + m['top'] + m['bottom']
    x2 = m['left'] + wa * scale + m['gap']
    y_low = m['bottom']
    y_top = m['bottom'] + hc * scale + m['vgap']
    rects = [(m['left'], y_top, wa * scale, hb * scale),
             (m['left'], y_low, wa * scale, hc * scale),
             (x2, y_low, wb * scale, hc * scale),
             (x2, y_top, col2 * scale, hb * scale)]
    limits = [((ax_lo, ax_hi), (ext_ab[0][1], ext_ab[1][1])),
              ((ax_lo, ax_hi), (c_lo, c_hi)),
              ((ext_bc[0][0], ext_bc[1][0]), (c_lo, c_hi))]
    return scale, fig_h, rects, limits
