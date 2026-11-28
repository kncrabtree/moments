"""Molecule figures (matplotlib): shaded ball-and-stick panels with the principal, rotor and rho axes.

The geometry (views, occlusion, label placement, layouts) is computed by render.py; this module
draws it. matplotlib is imported lazily, so importing rotmoments never needs it.
"""
from pathlib import Path

import numpy as np

from . import render as R
from .render import (BALL_FRACTION, DEFAULT_OVERLAYS, LABEL_MODES, LAYOUTS, MIN_LABEL_FONT, PAD, LABEL_PAD,
                     LIGHT, PLANE_VIEWS, SHADE_LAYERS, SHADINGS, STICK_RADIUS, Scene)

#line colors of rotors 1, 2, ... when there are several (cycled)
ROTOR_COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b']
#axis and rho colors of a single rotor
ONE_ROTOR_AXIS, ONE_ROTOR_RHO = '#1f5fbf', '#d62728'
RHO_DASH = (0, (4, 2))
HIDDEN_ALPHA = 0.28         # overlay parts that lie inside a ball or stick
TILT = (-15.0, 20.0)        # azimuth and elevation (degrees) of the panels of -3d
FORMATS = ('png', 'pdf', 'svg')


def _plt():
    try:
        from matplotlib import pyplot as plt
    except ImportError as e:
        raise ImportError('Plotting needs matplotlib: pip install rotmoments[plot], '
                          'or pass noplots=True (-s on the command line).') from e
    return plt


# -------------------------------------------------------------------- patches
def _rgb(c):
    from matplotlib import colors
    return np.asarray(colors.to_rgb(c))


def _mix(c, other, t):
    return tuple((1 - t) * _rgb(c) + t * _rgb(other))


def _edge(c):
    return tuple(_rgb(c) * R.EDGE_DARKEN)


def _luminance(c):
    r, g, b = _rgb(c)
    return 0.299 * r + 0.587 * g + 0.114 * b


SHADE_DARK = 0.35           # fraction of black in the darkest shade of a ball or stick
SHADE_LIGHT = {'layers': 0.7, 'highlight': 0.75}   # fraction of white in the brightest shade


FLAT_STICK_DARK = 0.2       # fraction of black in a flat stick's body
FLAT_STICK_LIGHT = 0.35     # fraction of white in a flat stick's stripe
FLAT_STICK_EDGE = 0.875     # stick outline width as a fraction of the ball outline width
FLAT_STRIPE_CENTER = 0.325  # stripe center offset, in stick radii, for a fully side-lit stick
FLAT_STRIPE_HALF = 0.325    # stripe half-width in stick radii


def _shaded_disc(center, r, color, shading, edge_lw):
    """Patches of one ball, back to front. 'flat': one disc in the element color with an
    outline; 'layers': discs that shrink and drift toward the light, darkening to the edge
    and lightening to the highlight; 'highlight': a dark base, a color disc displaced toward
    the light (so the dark ring is thin on the lit side) and one highlight ellipse."""
    from matplotlib.patches import Circle, Ellipse
    if shading == 'flat':
        return [Circle(center, r, fc=color, ec=_edge(color), lw=edge_lw)]
    out = [Circle(center, r, fc=_mix(color, 'black', SHADE_DARK), ec=_edge(color), lw=edge_lw)]
    if shading == 'highlight':
        out.append(Circle(np.asarray(center) + LIGHT * 0.10 * r, 0.86 * r, fc=color, ec='none'))
        out.append(Ellipse(np.asarray(center) + LIGHT * 0.38 * r, 0.42 * r, 0.32 * r,
                           angle=float(np.degrees(np.arctan2(LIGHT[1], LIGHT[0]))) + 90.0,
                           fc=_mix(color, 'white', SHADE_LIGHT['highlight']), ec='none'))
        return out
    n = SHADE_LAYERS
    for k in range(1, n + 1):
        t = k / n
        rk = r * (1 - 0.92 * t) if k < n else r * 0.12
        ck = np.asarray(center) + LIGHT * (r - rk) * 0.85
        col = (_mix(color, 'black', SHADE_DARK * (1 - 2 * t)) if t < 0.5
               else _mix(color, 'white', SHADE_LIGHT['layers'] * (2 * t - 1) ** 1.5))
        out.append(Circle(ck, rk, fc=col, ec='none'))
    return out


def _stick(p, q, w, color, shading, edge_lw, cap_end=True):
    """A half-bond (p, q are (x, y, depth) screen points; q is the bond midpoint) as patches.
    'flat': a body slightly darker than the element color, stroked on all four sides (without
    the cap at q when cap_end is False, so a bond between two atoms of one element shows no
    line at its midpoint), with a lighter stripe displaced toward the lit side by stick_shine. Shaded: a dark body, a color band and a highlight band,
    displaced the same way, using the darkening and lightening amounts of the balls."""
    from matplotlib.patches import PathPatch, Polygon
    from matplotlib.path import Path
    shine = R.stick_shine(p, q)
    if shine is None:
        return []
    nrm, off = shine
    p, q = np.asarray(p, float)[:2], np.asarray(q, float)[:2]

    def band(lo, hi, fc, ec='none', lw=0.0):
        return Polygon([p + lo * nrm, q + lo * nrm, q + hi * nrm, p + hi * nrm], closed=True, fc=fc, ec=ec, lw=lw)
    if shading == 'flat':
        c = FLAT_STRIPE_CENTER * w * (off @ nrm)
        body = _mix(color, 'black', FLAT_STICK_DARK)
        if cap_end:
            outline = band(-w, w, body, _edge(color), FLAT_STICK_EDGE * edge_lw)
        else:
            #an open path is filled as if closed but stroked only along its drawn segments
            outline = PathPatch(Path([q - w * nrm, p - w * nrm, p + w * nrm, q + w * nrm]),
                                fc=body, ec=_edge(color), lw=FLAT_STICK_EDGE * edge_lw)
        return [outline,
                band(c - FLAT_STRIPE_HALF * w, c + FLAT_STRIPE_HALF * w, _mix(color, 'white', FLAT_STICK_LIGHT))]
    c = off * w                                           # vector from the axis to the lit line
    cn = 0.5 * (c @ nrm)
    out = [band(-w, w, _mix(color, 'black', SHADE_DARK))]
    out.append(band(max(-w, cn - 0.75 * w), min(w, cn + 0.75 * w), color))
    out.append(band(cn - 0.22 * w, cn + 0.22 * w, _mix(color, 'white', SHADE_LIGHT[shading])))
    for sgn in (-1, 1):
        out.append(PathPatch(Path([p + sgn * w * nrm, q + sgn * w * nrm]), fill=False, ec=_edge(color), lw=edge_lw))
    return out


def _draw_scene(ax, scene, shading, edge_lw):
    """Balls and half-bonds in painter's order as one PatchCollection: one artist, and vector
    output stays vector."""
    from matplotlib.collections import PatchCollection
    n = scene.natoms
    patches = []
    for e in scene.order:
        if e < n:
            patches += _shaded_disc(scene.s[e, :2], scene.r[e], scene.colors[e], shading, edge_lw)
        else:
            h = e - n
            nb = len(scene.hb_atom) // 2
            same = scene.symbols is not None and \
                scene.symbols[scene.hb_atom[h]] == scene.symbols[scene.hb_atom[(h + nb) % (2 * nb)]]
            patches += _stick(scene.hb_start[h], scene.hb_end[h], STICK_RADIUS,
                              scene.colors[scene.hb_atom[h]], shading, edge_lw, cap_end=not same)
    pc = PatchCollection(patches, match_original=True, zorder=2)
    ax.add_collection(pc)
    return pc


# ------------------------------------------------------------------- overlays
def _rotor_style(n, several):
    """(axis color, rho color, axis label, rho label) of rotor n (0-based)."""
    if several:
        c = ROTOR_COLORS[n % len(ROTOR_COLORS)]
        return c, c, f'Rotor {n + 1} axis', rf'$\rho_{n + 1}$'
    return ONE_ROTOR_AXIS, ONE_ROTOR_RHO, 'Rotor axis', r'$\rho$'


def _line_angle(u):
    """Angle in degrees between the line along u and the a axis, in [0, 90]."""
    return float(np.degrees(np.arccos(min(1.0, abs(u[0]) / np.linalg.norm(u)))))


def legend_handles(result, overlays=DEFAULT_OVERLAYS, lw=1.1):
    """Legend handles of the rotor overlays, ordered so that a legend with one column per
    rotor (several rotors) shows the axis above rho. With the 'angles' overlay each entry
    carries the line's angle to the a axis."""
    from matplotlib.lines import Line2D
    several = len(result.rotors) > 1
    handles = []
    for n, rot in enumerate(result.rotors):
        c_ax, c_rho, l_ax, l_rho = _rotor_style(n, several)
        if 'axis' in overlays:
            if 'angles' in overlays:
                l_ax += f', ∠(axis, a) = {_line_angle(rot.axis):.1f}°'
            handles.append(Line2D([], [], color=c_ax, lw=lw, label=l_ax))
        if 'rho' in overlays:
            if 'angles' in overlays:
                l_rho += rf', ∠($\rho$, a) = {_line_angle(rot.rho_direction):.1f}°'
            handles.append(Line2D([], [], color=c_rho, lw=lw, ls=RHO_DASH, label=l_rho))
    return handles


def _legend_plan(result, overlays, font, lw, width):
    """(handles in fill order, ncol, rows, width in inches) of the rotor legend for a figure
    `width` inches wide. Entries wrap (see render.legend_layout) so the legend stays inside
    the figure. rows is 0 without legend entries."""
    handles = legend_handles(result, overlays, lw)
    if not handles:
        return [], 1, 0, 0.0
    per = len(handles) // len(result.rotors)
    labels = [h.get_label() for h in handles]
    groups = [labels[g * per:(g + 1) * per] for g in range(len(result.rotors))]
    ncol, rows, order, w = R.legend_layout(groups, font, (width - 0.2) * 72)
    return [handles[i] for i in order], ncol, rows, w / 72


def _add_legend(fig, plan, font):
    handles, ncol, rows, _ = plan
    if not handles:
        return
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0),
               fontsize=font, handlelength=2.2, columnspacing=1.2, borderaxespad=0.2)


def _draw_run(ax, xy, hidden, gid, **kw):
    line, = ax.plot(xy[:, 0], xy[:, 1], alpha=HIDDEN_ALPHA if hidden else 1.0, solid_capstyle='butt',
                    dash_capstyle='butt', **kw)
    line.set_gid(gid)
    return line


def _draw_overlays(ax, scene, result, overlays, xlim, ylim, lw, font, pcoords, radii, frame, spoke_pos=None):
    """Principal axes, rotor axes, rho vectors and rotor centers. In a framed plane view the
    principal axes are thin gray lines behind the molecule; otherwise short labeled spokes in
    front of it, faint where they pass behind a ball or stick. A rotor line is an infinite 3D
    line whose parts inside a ball or stick are drawn faint. Lines are computed over a widened
    extent (render.widen) and clipped by the axes."""
    xlim, ylim = R.widen(xlim, ylim)
    if 'principal' in overlays:
        if frame:
            for k, name in enumerate('abc'):
                seg = R.clip_segment(scene, np.zeros(3), np.eye(3)[k], xlim, ylim)
                if seg is not None:
                    line, = ax.plot(seg[:, 0], seg[:, 1], color='0.55', lw=0.5 * lw, zorder=1.5)
                    line.set_gid(f'principal.{name}')
        else:
            ends, _ = R.principal_spokes(scene, pcoords, radii)
            ts = np.linspace(0, 1, 400)
            for k, name in enumerate('abc'):
                pts = ends[k, 0] + ts[:, None] * (ends[k, 1] - ends[k, 0])
                hid = scene.hidden(pts)
                edges = np.flatnonzero(np.diff(hid.astype(int))) + 1
                for run in np.split(np.arange(len(ts)), edges):
                    if len(run) > 1:
                        _draw_run(ax, pts[run, :2], hid[run[0]], f'principal.{name}', color='0.45',
                                  lw=0.6 * lw, zorder=2.5)
                ax.text(spoke_pos[k, 0], spoke_pos[k, 1], name, ha='center', va='center', fontsize=font,
                        style='italic', color='0.3', zorder=6)
    several = len(result.rotors) > 1
    for n, rot in enumerate(result.rotors):
        c_ax, c_rho, _, _ = _rotor_style(n, several)
        for key, point, direction, color, ls, z in (
                ('axis', rot.axis_point, rot.axis, c_ax, '-', 3.0),
                ('rho', np.zeros(3), rot.rho_direction, c_rho, RHO_DASH, 3.1)):
            if key not in overlays:
                continue
            for xy, hid in R.line_runs(scene, point, direction, xlim, ylim):
                if len(xy) == 1:
                    m, = ax.plot(xy[:, 0], xy[:, 1], marker='o', ms=3, ls='none', color=color, zorder=z)
                    m.set_gid(f'rotor{n + 1}.{key}')
                else:
                    _draw_run(ax, xy, hid, f'rotor{n + 1}.{key}', color=color, lw=lw, ls=ls, zorder=z)
        if 'com' in overlays:
            idx = list(rot.rotor_atoms)
            m = result.masses[idx]
            c = scene.R @ ((m[:, None] * pcoords[idx]).sum(0) / m.sum())
            marker, = ax.plot(c[0], c[1], marker='P', ms=5, mfc='white', mec=c_ax, mew=1.0, zorder=6, ls='none')
            marker.set_gid(f'rotor{n + 1}.com')


# --------------------------------------------------------------------- labels
def _label_font(font):
    return max(font - 2.0, MIN_LABEL_FONT)


def _label_texts(result, index_base):
    return [R.atom_label(a, i, index_base) for i, a in enumerate(result.atoms)]


def _plans(mode, result, panels, fixed, font, overlays, index_base, ref=None, ref_fixed=None):
    """Label plans per panel: lists of LabelPlan to draw, or None for 'inside' and 'none'.
    'all' places every group; 'auto' drops crowded labels but keeps every atom labeled in
    some panel (unless that costs more than render.FORCE_LABEL_COST), re-placing the kept
    groups once the dropped ones no longer take room. fixed holds, per panel, the boxes of
    the spoke labels. The selection is made on the panels `ref` (with boxes ref_fixed) when
    given, else on the panels themselves."""
    if mode in ('inside', 'none'):
        return [None] * len(panels)
    texts = _label_texts(result, index_base)
    fs = _label_font(font)

    def run(p, fix, keep=None):
        k = p.k
        lines = [(a * k, b * k) for a, b in R.overlay_segments(p.scene, result, overlays)]
        return R.place_labels(p.scene, R.label_groups(p.scene, texts), k, fs, p.xlim, p.ylim, lines, keep, fix)
    plans = [run(p, fx) for p, fx in zip(panels, fixed)]
    if mode == 'all':
        return plans
    sel = plans if ref is None else [run(p, fx) for p, fx in zip(ref, ref_fixed)]
    keeps = R.select_labels(sel, len(result.atoms))
    if ref is None:
        return [pl if len(kp) == len(pl) else run(p, fx, kp) for pl, kp, p, fx in zip(plans, keeps, panels, fixed)]
    return [run(p, fx, kp) for kp, p, fx in zip(keeps, panels, fixed)]


def _draw_labels(ax, scene, mode, plans, font, texts):
    from matplotlib import patheffects
    fs = _label_font(font)
    xy = scene.s[:, :2]
    if mode == 'inside':
        for lead, members, text in R.label_groups(scene, texts):
            color = 'black' if _luminance(scene.colors[lead]) > 0.45 else 'white'
            ann = ax.annotate(text, xy=xy[lead], ha='center', va='center', fontsize=fs, color=color, zorder=5)
            ann.set_clip_box(ax.bbox)
            ann.set_clip_on(True)
    elif plans:
        halo = [patheffects.withStroke(linewidth=1.6, foreground='white')]
        for p in plans:
            ann = ax.annotate(p.text, xy=xy[p.lead], xytext=p.offset, textcoords='offset points', ha='center',
                              va='center', fontsize=fs, zorder=5, path_effects=halo)
            ann.set_clip_box(ax.bbox)
            ann.set_clip_on(True)


# --------------------------------------------------------------------- panels
class _Panel:
    """One view of a figure: its Scene, limits, scale (points per angstrom) and axes."""

    def __init__(self, scene, name, xlim, ylim, k, frame, ax=None):
        self.scene, self.name, self.xlim, self.ylim, self.k = scene, name, xlim, ylim, k
        self.frame, self.ax = frame, ax


def _label_pad(labels):
    return PAD + (LABEL_PAD if labels in ('auto', 'all') else 0.0)


def _extent(scene, view, pcoords, radii, labels):
    """Content extent of a view: framed plane views pad for tick labels and, with labels beside
    the balls, label room; frameless views include their spokes."""
    pad = _label_pad(labels)
    if R.plane_name(view) is not None:
        return scene.extent(pad)
    return R.spoke_extent(scene, pcoords, radii, pad)


def _decorate(ax, panel, view_name, st):
    if panel.frame:
        from matplotlib.ticker import MaxNLocator
        xn, yn = R.AXIS_NAMES[panel.name]
        ax.set_xlabel(f'{xn} (Å)', fontsize=st['font'], labelpad=1.5)
        ax.set_ylabel(f'{yn} (Å)', fontsize=st['font'], labelpad=1.5)
        ax.apply_aspect()
        pos, fig = ax.get_position(), ax.figure
        size = (pos.width * fig.get_figwidth(), pos.height * fig.get_figheight())
        for axis, inches in ((ax.xaxis, size[0]), (ax.yaxis, size[1])):
            axis.set_major_locator(MaxNLocator(nbins=R.tick_bins(inches, st['font'] - 1), steps=[1, 2, 5, 10]))
        ax.tick_params(direction='out', length=2.5, width=0.6, labelsize=st['font'] - 1, pad=1.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    else:
        ax.set_axis_off()
        if view_name:
            ax.set_title(view_name, fontsize=st['font'] - 1, pad=1)


def _spoke_boxes(panels, geom, font, overlays):
    """(spoke label positions, label boxes) per panel; frameless panels only."""
    pcoords, radii = geom
    spokes, fixed = [], []
    for p in panels:
        if p.frame or 'principal' not in overlays:
            spokes.append(None)
            fixed.append([])
        else:
            ends, cand = R.principal_spokes(p.scene, pcoords, radii)
            pos, boxes = R.spoke_labels(p.scene, ends, cand, p.k, font, p.xlim, p.ylim)
            spokes.append(pos)
            fixed.append(boxes)
    return spokes, fixed


def _populate(panels, result, geom, st, labels, overlays, shading, index_base, titles, ref=None):
    """Draw every panel (molecule, overlays, labels) into its axes. Every panel has equal
    aspect, so a caller who changes the limits afterward keeps round balls. ref: panels (no
    axes) whose geometry decides which atoms are labeled in which panel."""
    pcoords, radii = geom
    spokes, fixed = _spoke_boxes(panels, geom, st['font'], overlays)
    rfixed = _spoke_boxes(ref, geom, st['font'], overlays)[1] if ref else None
    plans = _plans(labels, result, panels, fixed, st['font'], overlays, index_base, ref, rfixed)
    texts = _label_texts(result, index_base)
    for p, plan, title, spoke in zip(panels, plans, titles, spokes):
        ax = p.ax
        ax.set_xlim(*p.xlim)
        ax.set_ylim(*p.ylim)
        ax.set_aspect('equal', adjustable='box')
        _draw_scene(ax, p.scene, shading, st['edge'])
        _draw_overlays(ax, p.scene, result, overlays, p.xlim, p.ylim, st['lw'], st['font'], pcoords, radii,
                       p.frame, spoke)
        if labels != 'none':
            _draw_labels(ax, p.scene, labels, plan, st['font'], texts)
        _decorate(ax, p, title, st)


def _check_modes(labels, layout=None, shading=None):
    if labels not in LABEL_MODES:
        raise ValueError(f'unknown label mode {labels!r}; choose from {", ".join(LABEL_MODES)}')
    if layout is not None and layout not in LAYOUTS:
        raise ValueError(f'unknown plot layout {layout!r}; choose from {", ".join(LAYOUTS)}')
    if shading is not None and shading not in SHADINGS:
        raise ValueError(f'unknown shading {shading!r}; choose from {", ".join(SHADINGS)}')


def _style(preset):
    p = R.check_preset(preset)
    return dict(width=p['width'], font=p['font'], lw=p['lw'], edge=p['edge'])


def _view_matrix(view):
    if isinstance(view, str):
        if view in PLANE_VIEWS:
            return PLANE_VIEWS[view], view
        raise ValueError(f'unknown view {view!r}; use ab, ac, bc, oblique, (azim, elev) or a 3x3 matrix')
    view = np.asarray(view, float)
    if view.shape == (2,):
        return R.oblique_view(*view), None
    if view.shape == (3, 3):
        return view, None
    raise ValueError('view must be ab, ac, bc, oblique, an (azim, elev) pair or a 3x3 matrix')


def _oblique_matrix(oblique, pcoords, radii, bonds):
    """The view of the oblique panel: automatic for True or 'auto', else (azim, elev) from ab."""
    if oblique is True or (isinstance(oblique, str) and oblique == 'auto'):
        return R.auto_view(pcoords, radii, bonds)
    return R.oblique_view(*oblique)


def plot_molecule(result, view='ab', ax=None, *, labels='auto', index_base=0, overlays=DEFAULT_OVERLAYS,
                  shading='flat', ball_fraction=BALL_FRACTION, preset='double'):
    """Draw one view of the molecule with its overlays and return the Axes.

    view is 'ab', 'ac', 'bc', 'oblique' (the automatic view), an (azim, elev) pair in degrees
    from the ab view, or a 3x3 view matrix (see render.py). Plane views get a frame with
    ticks in angstrom; others are frameless with labeled principal-axis spokes. shading is
    'flat' (element colors with outlines), 'layers' or 'highlight'. With ax=None a new figure
    of the preset's width is made, with the rotor legend; with an Axes, the function sets
    equal aspect and the limits and places labels using that Axes' size, so a caller who
    resizes the figure afterward should redraw. Atom labels are Annotation objects
    (ax.findobj(Annotation)). The label mode 'auto' labels every atom here, since a single
    panel has nowhere else to label it."""
    plt = _plt()
    _check_modes(labels, shading=shading)
    overlays = R.parse_overlays(overlays)
    st = _style(preset)
    pcoords, radii, colors, bonds = R.scene_arrays(result, ball_fraction)
    if isinstance(view, str) and view == 'oblique':
        mat, name = R.auto_view(pcoords, radii, bonds), None
    else:
        mat, name = _view_matrix(view)
    scene = Scene(pcoords, radii, colors, bonds, mat, symbols=[a.symbol for a in result.atoms])
    lo, hi = _extent(scene, mat, pcoords, radii, labels)
    frame = R.plane_name(mat) is not None
    if ax is None:
        plan = _legend_plan(result, overlays, st['font'], st['lw'], st['width'])
        m = R.margins(st['font'], plan[2], frame)
        if not frame:
            m['top'] = m['right']
        scale, fig_h, rects, limits = R.row_layout([(lo, hi)], st['width'], m)
        fig = plt.figure(figsize=(st['width'], fig_h))
        fig.set_label(name or 'oblique')
        x0, y0, w, h = rects[0]
        ax = fig.add_axes([x0 / st['width'], y0 / fig_h, w / st['width'], h / fig_h])
        (xlim, ylim), k = limits[0], 72 * scale
        _add_legend(fig, plan, st['font'])
    else:
        ax.set_aspect('equal')
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.apply_aspect()
        pos = ax.get_position()
        k = 72 * pos.width * ax.figure.get_figwidth() / (hi[0] - lo[0])
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
    panel = _Panel(scene, name or 'ab', xlim, ylim, k, frame, ax=ax)
    _populate([panel], result, (pcoords, radii), st, labels, overlays, shading, index_base, [None])
    return ax


def _planes_figures(result, scenes, views, names, layout, labels, overlays, shading, index_base, st,
                    geom, tilted, oblique_view_matrix, colors, bonds):
    """The three plane (or tilted) panels: one figure in a row or a third-angle grid, or three
    figures on one scale ('separate'). Label selection is made over the three panels together
    in every layout. Returns (figs, axes)."""
    plt = _plt()
    pcoords, radii = geom
    framed = not tilted
    W = st['width']
    plan = _legend_plan(result, overlays, st['font'], st['lw'], W)
    m = R.margins(st['font'], plan[2], framed)
    if layout == 'grid' and framed:
        m['top'] = R.margins(st['font'], plan[2], False)['top']      # room for the title of the oblique cell
    ext = [_extent(s, v, pcoords, radii, labels) for s, v in zip(scenes, views)]
    titles = [None if framed else n for n in names]
    figs = []
    if layout == 'separate':
        scale = min((W - m['left'] - m['right']) / (hi[0] - lo[0]) for lo, hi in ext)
        panels = []
        for s, n, (lo, hi) in zip(scenes, names, ext):
            w, h = (hi - lo) * scale
            fw = min(W, max(w + m['left'] + m['right'], plan[3] + 0.2))
            fh = h + m['top'] + m['bottom']
            fig = plt.figure(figsize=(fw, fh))
            fig.set_label(n)
            x0 = m['left'] + 0.5 * (fw - w - m['left'] - m['right'])
            ax = fig.add_axes([x0 / fw, m['bottom'] / fh, w / fw, h / fh])
            panels.append(_Panel(s, n, (lo[0], hi[0]), (lo[1], hi[1]), 72 * scale, framed, ax=ax))
            _add_legend(fig, plan, st['font'])
            figs.append(fig)
        rscale, _, _, rlimits = R.row_layout(ext, W, m)
        ref = [_Panel(sc, n, xl, yl, 72 * rscale, framed) for sc, n, (xl, yl) in zip(scenes, names, rlimits)]
        _populate(panels, result, geom, st, labels, overlays, shading, index_base, titles, ref)
        return figs, [p.ax for p in panels]
    if layout == 'grid':
        scale, fig_h, rects, limits = R.grid_layout(ext[0], ext[1], ext[2], W, m)
    else:
        scale, fig_h, rects, limits = R.row_layout(ext, W, m)
    fig = plt.figure(figsize=(W, fig_h))
    fig.set_label('planes')
    axes = [fig.add_axes([x / W, y / fig_h, w / W, h / fig_h]) for x, y, w, h in rects[:3]]
    k = 72 * scale
    panels = [_Panel(s, n, xl, yl, k, framed, ax=ax)
              for s, n, (xl, yl), ax in zip(scenes, names, limits, axes)]
    if layout == 'grid':
        sc = Scene(pcoords, radii, colors, bonds, oblique_view_matrix, symbols=[a.symbol for a in result.atoms])
        lo, hi = R.spoke_extent(sc, pcoords, radii, _label_pad(labels))
        x, y, w, h = rects[3]
        lo, hi = R.fit_limits(lo, hi, w, h)
        oax = fig.add_axes([x / W, y / fig_h, w / W, h / fig_h])
        panels.append(_Panel(sc, 'oblique', (lo[0], hi[0]), (lo[1], hi[1]), 72 * w / (hi[0] - lo[0]), False, ax=oax))
        titles.append('oblique')
    _populate(panels, result, geom, st, labels, overlays, shading, index_base, titles)
    _add_legend(fig, plan, st['font'])
    return [fig], axes


def _oblique_figure(result, labels, overlays, shading, index_base, st, geom, scene):
    plt = _plt()
    pcoords, radii = geom
    plan = _legend_plan(result, overlays, st['font'], st['lw'], st['width'])
    m = R.margins(st['font'], plan[2], False)
    m['top'] = m['right']
    lo, hi = R.spoke_extent(scene, pcoords, radii, _label_pad(labels))
    W = st['width']
    scale, fig_h, rects, limits = R.row_layout([(lo, hi)], W, m)
    fig = plt.figure(figsize=(W, fig_h))
    fig.set_label('oblique')
    x, y, w, h = rects[0]
    ax = fig.add_axes([x / W, y / fig_h, w / W, h / fig_h])
    panel = _Panel(scene, 'oblique', limits[0][0], limits[0][1], 72 * scale, False, ax=ax)
    mode = 'all' if labels == 'auto' else labels
    _populate([panel], result, geom, st, mode, overlays, shading, index_base, [None])
    _add_legend(fig, plan, st['font'])
    return fig, ax


def _default_layout(result, scenes, views, geom, labels, overlays, st):
    """'row', or 'grid' when the row's tallest panel would be below ROW_MIN_ASPECT of the width."""
    pcoords, radii = geom
    plan = _legend_plan(result, overlays, st['font'], st['lw'], st['width'])
    m = R.margins(st['font'], plan[2], True)
    ext = [_extent(s, v, pcoords, radii, labels) for s, v in zip(scenes, views)]
    scale, fig_h, _, _ = R.row_layout(ext, st['width'], m)
    tallest = max(hi[1] - lo[1] for lo, hi in ext) * scale
    return 'row' if tallest >= R.ROW_MIN_ASPECT * st['width'] else 'grid'


def plot_result(result, plot3d=False, *, layout=None, oblique=False, preset='double', labels='auto',
                index_base=0, overlays=DEFAULT_OVERLAYS, shading='flat', ball_fraction=BALL_FRACTION):
    """Draw the molecule and the rotor overlays of a Result. Returns (figs, axes).

    layout 'row' (the default) puts the ab, ac and bc panels in one figure labeled 'planes',
    each box as tall as its content on one scale; 'grid' arranges them third-angle with the
    oblique view in the fourth cell; 'separate' makes three figures labeled 'ab', 'ac', 'bc'
    on one scale, with the label selection of the combined figure. Without a layout, the row
    becomes the grid when its tallest panel is shorter than render.ROW_MIN_ASPECT of the
    figure width (an elongated molecule); a named layout is always honored.
    plot3d tilts every panel (azimuth -15, elevation 20 degrees) and defaults to 'separate';
    the grid needs exact plane views and raises ValueError with plot3d.
    oblique (True, 'auto' or an (azim, elev) pair from the ab view) appends one figure labeled
    'oblique'. shading is 'flat' (default), 'layers' or 'highlight'. axes holds the ab, ac
    and bc Axes."""
    _check_modes(labels, layout, shading)
    if plot3d and layout == 'grid':
        raise ValueError('the grid layout needs exact plane views; it cannot be combined with plot3d')
    overlays = R.parse_overlays(overlays)
    st = _style(preset)
    pcoords, radii, colors, bonds = R.scene_arrays(result, ball_fraction)
    geom = (pcoords, radii)
    names = ['ab', 'ac', 'bc']
    views = [R.oblique_view(*TILT, base=n) if plot3d else PLANE_VIEWS[n] for n in names]
    scenes = [Scene(pcoords, radii, colors, bonds, v, symbols=[a.symbol for a in result.atoms]) for v in views]
    if layout is None:
        layout = 'separate' if plot3d else _default_layout(result, scenes, views, geom, labels, overlays, st)
    obl = None
    if layout == 'grid' or oblique:
        obl = _oblique_matrix(oblique or 'auto', pcoords, radii, bonds)
    figs, axes = _planes_figures(result, scenes, views, names, layout, labels, overlays, shading, index_base,
                                 st, geom, plot3d, obl, colors, bonds)
    if oblique:
        fig, _ = _oblique_figure(result, labels, overlays, shading, index_base, st, geom,
                                 Scene(pcoords, radii, colors, bonds, obl, symbols=[a.symbol for a in result.atoms]))
        figs.append(fig)
    return figs, axes


def split_plot_name(name):
    """(base, format) of a plot file name: a trailing .png, .pdf or .svg is stripped and
    named as the format, else the name is the base and the format None."""
    suffix = Path(name).suffix.lower().lstrip('.')
    if suffix in FORMATS:
        return str(Path(name).with_suffix('')), suffix
    return str(name), None


def save_figures(figs, plotfile, formats=('png',), dpi=300, transparent=False):
    """Write each figure to {plotfile}-{figure label}.{format}: -planes, -ab, -ac, -bc or
    -oblique, so the caller's order does not matter. dpi applies to PNG only. With transparent
    the figure background is clear; label halos stay white so the labels read on any
    background. Returns the paths written."""
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise ValueError(f'unknown plot format {bad[0]!r}; choose from {", ".join(FORMATS)}')
    paths = []
    for fig in figs:
        if transparent:
            fig.patch.set_alpha(0)
        for fmt in formats:
            path = f'{plotfile}-{fig.get_label()}.{fmt}'
            fig.savefig(path, dpi=dpi, transparent=transparent)
            paths.append(path)
    return paths
