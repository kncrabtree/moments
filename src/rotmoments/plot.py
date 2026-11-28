"""Molecule figures (matplotlib): shaded ball-and-stick panels with the principal, rotor and rho axes.

The geometry (views, occlusion, label placement, layouts) is computed by render.py; this module
draws it. matplotlib is imported lazily, so importing rotmoments never needs it.
"""
from pathlib import Path

import numpy as np

from . import render as R
from .render import (BALL_FRACTION, DEFAULT_OVERLAYS, LABEL_MODES, LAYOUTS, MIN_LABEL_FONT, PAD, LABEL_PAD,
                     LIGHT, PLANE_VIEWS, STICK_RADIUS, SHADE_LAYERS, Scene)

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
    return tuple(_rgb(c) * 0.45)


def _luminance(c):
    r, g, b = _rgb(c)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _shaded_disc(center, r, color, shading):
    """Patches of one ball, back to front. 'layers': discs that shrink and drift toward the
    light, darkening to the edge and lightening to the highlight; 'highlight': a base disc and
    one highlight ellipse; 'flat': one disc."""
    from matplotlib.patches import Circle, Ellipse
    if shading == 'flat':
        return [Circle(center, r, fc=color, ec=_edge(color), lw=0.4)]
    out = [Circle(center, r, fc=_mix(color, 'black', 0.35), ec=_edge(color), lw=0.4)]
    if shading == 'highlight':
        out.append(Circle(center, 0.86 * r, fc=color, ec='none'))
        out.append(Ellipse(center + LIGHT * 0.38 * r, 0.42 * r, 0.32 * r, angle=40,
                           fc=_mix(color, 'white', 0.75), ec='none'))
        return out
    n = SHADE_LAYERS
    for k in range(1, n + 1):
        t = k / n
        rk = r * (1 - 0.92 * t) if k < n else r * 0.12
        ck = np.asarray(center) + LIGHT * (r - rk) * 0.85
        col = (_mix(color, 'black', 0.35 * (1 - 2 * t)) if t < 0.5
               else _mix(color, 'white', 0.7 * (2 * t - 1) ** 1.5))
        out.append(Circle(ck, rk, fc=col, ec='none'))
    return out


def _stick(p, q, w, color):
    """A half-bond as a body quad plus a lighter stripe offset toward the light."""
    from matplotlib.patches import Polygon
    nrm = R.highlight_normal(p, q)
    if nrm is None:
        return []
    body = Polygon([p + w * nrm, q + w * nrm, q - w * nrm, p - w * nrm], closed=True,
                   fc=_mix(color, 'black', 0.2), ec=_edge(color), lw=0.35)
    off = nrm * w * 0.25
    stripe = Polygon([p + off + 0.4 * w * nrm, q + off + 0.4 * w * nrm,
                      q + off - 0.25 * w * nrm, p + off - 0.25 * w * nrm], closed=True,
                     fc=_mix(color, 'white', 0.35), ec='none')
    return [body, stripe]


def _draw_scene(ax, scene, shading):
    """Balls and half-bonds in painter's order as one PatchCollection: one artist, and vector
    output stays vector."""
    from matplotlib.collections import PatchCollection
    n = scene.natoms
    patches = []
    for e in scene.order:
        if e < n:
            patches += _shaded_disc(scene.s[e, :2], scene.r[e], scene.colors[e], shading)
        else:
            h = e - n
            patches += _stick(scene.hb_start[h, :2], scene.hb_end[h, :2], STICK_RADIUS,
                              scene.colors[scene.hb_atom[h]])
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


def _legend_rows(result, overlays):
    per = ('axis' in overlays) + ('rho' in overlays)
    if not result.rotors or not per:
        return 0
    return 2 if len(result.rotors) > 1 and per == 2 else 1


def _add_legend(fig, result, overlays, font, lw):
    handles = legend_handles(result, overlays, lw)
    if not handles:
        return
    several = len(result.rotors) > 1
    fig.legend(handles=handles, loc='lower center', ncol=len(result.rotors) if several else len(handles),
               frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=font, handlelength=2.2,
               columnspacing=1.2, borderaxespad=0.2)


def _draw_run(ax, xy, hidden, gid, **kw):
    line, = ax.plot(xy[:, 0], xy[:, 1], alpha=HIDDEN_ALPHA if hidden else 1.0, solid_capstyle='butt',
                    dash_capstyle='butt', **kw)
    line.set_gid(gid)
    return line


def _draw_overlays(ax, scene, result, overlays, xlim, ylim, lw, font, pcoords, radii, frame):
    """Principal axes, rotor axes, rho vectors and rotor centers. In a framed plane view the
    principal axes are thin gray lines behind the molecule; otherwise short labeled spokes.
    A rotor line is an infinite 3D line whose parts inside a ball or stick are drawn faint."""
    from matplotlib.lines import Line2D
    if 'principal' in overlays:
        if frame:
            for k, name in enumerate('abc'):
                seg = R.clip_segment(scene, np.zeros(3), np.eye(3)[k], xlim, ylim)
                if seg is not None:
                    line, = ax.plot(seg[:, 0], seg[:, 1], color='0.55', lw=0.5 * lw, zorder=1.5)
                    line.set_gid(f'principal.{name}')
        else:
            ends, labels = R.principal_spokes(scene, pcoords, radii)
            ts = np.linspace(0, 1, 400)
            for k, name in enumerate('abc'):
                pts = ends[k, 0] + ts[:, None] * (ends[k, 1] - ends[k, 0])
                hid = scene.hidden(pts)
                edges = np.flatnonzero(np.diff(hid.astype(int))) + 1
                for run in np.split(np.arange(len(ts)), edges):
                    if len(run) > 1:
                        _draw_run(ax, pts[run, :2], hid[run[0]], f'principal.{name}', color='0.45',
                                  lw=0.6 * lw, zorder=1.5)
                ax.text(labels[k, 0], labels[k, 1], name, ha='center', va='center', fontsize=font,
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


def _plans(mode, result, scenes, limits, ks, font, overlays, index_base):
    """Label plans per panel: lists of LabelPlan to draw, or None for 'inside' and 'none'.
    'all' places every group; 'auto' drops crowded labels but keeps every atom labeled in
    some panel, re-placing the kept groups once the dropped ones no longer take room."""
    if mode in ('inside', 'none'):
        return [None] * len(scenes)
    texts = _label_texts(result, index_base)
    fs = _label_font(font)

    def run(scene, lim, k, keep=None):
        lines = [(a * k, b * k) for a, b in R.overlay_segments(scene, result, overlays)]
        return R.place_labels(scene, R.label_groups(scene, texts), k, fs, lim[0], lim[1], lines, keep)
    plans = [run(s, lim, k) for s, lim, k in zip(scenes, limits, ks)]
    if mode == 'all':
        return plans
    keeps = R.select_labels(plans, len(result.atoms))
    return [p if len(kp) == len(p) else run(s, lim, k, kp)
            for p, kp, s, lim, k in zip(plans, keeps, scenes, limits, ks)]


def _draw_labels(ax, scene, mode, plans, font, texts):
    from matplotlib import patheffects
    fs = _label_font(font)
    xy = scene.s[:, :2]
    if mode == 'inside':
        for lead, members, text in R.label_groups(scene, texts):
            color = 'black' if _luminance(scene.colors[lead]) > 0.45 else 'white'
            ax.annotate(text, xy=xy[lead], ha='center', va='center', fontsize=fs, color=color, zorder=5)
    elif plans:
        halo = [patheffects.withStroke(linewidth=1.6, foreground='white')]
        for p in plans:
            ax.annotate(p.text, xy=xy[p.lead], xytext=p.offset, textcoords='offset points', ha='center',
                        va='center', fontsize=fs, zorder=5, path_effects=halo)


# --------------------------------------------------------------------- panels
class _Panel:
    """One view of a figure: its Scene, axes rectangle in inches, limits and scale."""

    def __init__(self, scene, name, xlim, ylim, k, frame, rect=None, ax=None):
        self.scene, self.name, self.xlim, self.ylim, self.k = scene, name, xlim, ylim, k
        self.frame, self.rect, self.ax = frame, rect, ax


def _extent(scene, view, pcoords, radii, labels):
    """Content extent of a view: framed plane views pad for tick labels and, with labels beside
    the balls, label room; frameless views include their spokes."""
    pad = PAD + (LABEL_PAD if labels in ('auto', 'all') else 0.0)
    if R.plane_name(view) is not None:
        return scene.extent(pad)
    return R.spoke_extent(scene, pcoords, radii, pad)


def _decorate(ax, panel, view_name, tick, st):
    if panel.frame:
        xn, yn = R.AXIS_NAMES[panel.name]
        ax.set_xlabel(f'{xn} (Å)', fontsize=st['font'], labelpad=1.5)
        ax.set_ylabel(f'{yn} (Å)', fontsize=st['font'], labelpad=1.5)
        from matplotlib.ticker import MultipleLocator
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.tick_params(direction='out', length=2.5, width=0.6, labelsize=st['font'] - 1, pad=1.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
    else:
        ax.set_axis_off()
        if view_name:
            ax.set_title(view_name, fontsize=st['font'] - 1, pad=1)


def _populate(panels, result, geom, st, labels, overlays, shading, index_base, tick, titles):
    """Draw every panel (molecule, overlays, labels) into its axes."""
    pcoords, radii = geom
    plans = _plans(labels, result, [p.scene for p in panels], [(p.xlim, p.ylim) for p in panels],
                   [p.k for p in panels], st['font'], overlays, index_base)
    texts = _label_texts(result, index_base)
    for p, plan, title in zip(panels, plans, titles):
        ax = p.ax
        ax.set_xlim(*p.xlim)
        ax.set_ylim(*p.ylim)
        _draw_scene(ax, p.scene, shading)
        _draw_overlays(ax, p.scene, result, overlays, p.xlim, p.ylim, st['lw'], st['font'], pcoords, radii,
                       p.frame)
        if labels != 'none':
            _draw_labels(ax, p.scene, labels, plan, st['font'], texts)
        _decorate(ax, p, title, tick, st)


def _check_modes(labels, layout=None):
    if labels not in LABEL_MODES:
        raise ValueError(f'unknown label mode {labels!r}; choose from {", ".join(LABEL_MODES)}')
    if layout is not None and layout not in LAYOUTS:
        raise ValueError(f'unknown plot layout {layout!r}; choose from {", ".join(LAYOUTS)}')


def _style(preset):
    p = R.check_preset(preset)
    return dict(width=p['width'], font=p['font'], lw=p['lw'])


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
                  shading='layers', ball_fraction=BALL_FRACTION, preset='double'):
    """Draw one view of the molecule with its overlays and return the Axes.

    view is 'ab', 'ac', 'bc', 'oblique' (the automatic view), an (azim, elev) pair in degrees
    from the ab view, or a 3x3 view matrix (see render.py). Plane views get a frame with
    ticks in angstrom; others are frameless with labeled principal-axis spokes. With ax=None a
    new figure of the preset's width is made, with the rotor legend; with an Axes, the
    function sets equal aspect and the limits and places labels using that Axes' size, so a
    caller who resizes the figure afterward should redraw. Atom labels are Annotation
    objects (ax.findobj(Annotation)). The label mode 'auto' labels every atom here, since
    a single panel has nowhere else to label it."""
    plt = _plt()
    _check_modes(labels)
    overlays = R.parse_overlays(overlays)
    st = _style(preset)
    pcoords, radii, colors, bonds = R.scene_arrays(result, ball_fraction)
    if isinstance(view, str) and view == 'oblique':
        mat, name = R.auto_view(pcoords, radii, bonds), None
    else:
        mat, name = _view_matrix(view)
    scene = Scene(pcoords, radii, colors, bonds, mat)
    lo, hi = _extent(scene, mat, pcoords, radii, labels)
    frame = R.plane_name(mat) is not None
    tick = R.tick_step(max(hi - lo))
    if ax is None:
        m = R.margins(st['font'], _legend_rows(result, overlays), frame)
        if not frame:
            m['top'] = m['right']
        scale, fig_h, rects, limits = R.row_layout([(lo, hi)], st['width'], m)
        fig = plt.figure(figsize=(st['width'], fig_h))
        fig.set_label(name or 'oblique')
        x0, y0, w, h = rects[0]
        ax = fig.add_axes([x0 / st['width'], y0 / fig_h, w / st['width'], h / fig_h])
        (xlim, ylim), k = limits[0], 72 * scale
        _add_legend(fig, result, overlays, st['font'], st['lw'])
    else:
        ax.set_aspect('equal')
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.apply_aspect()
        pos = ax.get_position()
        k = 72 * pos.width * ax.figure.get_figwidth() / (hi[0] - lo[0])
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
    panel = _Panel(scene, name or 'ab', xlim, ylim, k, frame, ax=ax)
    _populate([panel], result, (pcoords, radii), st, labels, overlays, shading, index_base, tick, [None])
    ax.set_aspect('equal')
    return ax


def _planes_figure(result, scenes, views, names, layout, labels, overlays, shading, index_base, st,
                   geom, tilted, oblique_view_matrix, colors, bonds):
    """One figure holding the three plane (or tilted) panels, in a row or a third-angle grid."""
    plt = _plt()
    pcoords, radii = geom
    framed = not tilted
    rows = _legend_rows(result, overlays)
    m = R.margins(st['font'], rows, framed)
    ext = [_extent(s, v, pcoords, radii, labels) for s, v in zip(scenes, views)]
    tick = R.tick_step(max(max(hi - lo) for lo, hi in ext))
    W = st['width']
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
    titles = [None if framed else n for n in names]
    if layout == 'grid':
        sc = Scene(pcoords, radii, colors, bonds, oblique_view_matrix)
        lo, hi = R.spoke_extent(sc, pcoords, radii, PAD + (LABEL_PAD if labels in ('auto', 'all') else 0.0))
        x, y, w, h = rects[3]
        lo, hi = R.fit_limits(lo, hi, w, h)
        oax = fig.add_axes([x / W, y / fig_h, w / W, h / fig_h])
        panels.append(_Panel(sc, 'oblique', (lo[0], hi[0]), (lo[1], hi[1]), 72 * w / (hi[0] - lo[0]), False, ax=oax))
        titles.append(None)
    _populate(panels, result, geom, st, labels, overlays, shading, index_base, tick, titles)
    _add_legend(fig, result, overlays, st['font'], st['lw'])
    return fig, axes


def _oblique_figure(result, view_matrix, labels, overlays, shading, index_base, st, geom, scene):
    plt = _plt()
    pcoords, radii = geom
    rows = _legend_rows(result, overlays)
    m = R.margins(st['font'], rows, False)
    m['top'] = m['right']
    lo, hi = R.spoke_extent(scene, pcoords, radii, PAD + (LABEL_PAD if labels in ('auto', 'all') else 0.0))
    W = st['width']
    scale, fig_h, rects, limits = R.row_layout([(lo, hi)], W, m)
    fig = plt.figure(figsize=(W, fig_h))
    fig.set_label('oblique')
    x, y, w, h = rects[0]
    ax = fig.add_axes([x / W, y / fig_h, w / W, h / fig_h])
    panel = _Panel(scene, 'oblique', limits[0][0], limits[0][1], 72 * scale, False, ax=ax)
    mode = 'all' if labels == 'auto' else labels
    _populate([panel], result, geom, st, mode, overlays, shading, index_base, 1.0, [None])
    _add_legend(fig, result, overlays, st['font'], st['lw'])
    return fig, ax


def plot_result(result, plot3d=False, *, layout=None, oblique=False, preset='double', labels='auto',
                index_base=0, overlays=DEFAULT_OVERLAYS, shading='layers', ball_fraction=BALL_FRACTION):
    """Draw the molecule and the rotor overlays of a Result. Returns (figs, axes).

    layout 'row' (the default) puts the ab, ac and bc panels in one figure labeled 'planes',
    each box as tall as its content on one scale; 'grid' arranges them third-angle with the
    oblique view in the fourth cell; 'separate' makes three figures labeled 'ab', 'ac', 'bc'.
    plot3d tilts every panel (azimuth -15, elevation 20 degrees) and defaults to 'separate'.
    oblique (True, 'auto' or an (azim, elev) pair from the ab view) appends one figure labeled
    'oblique'. axes holds the ab, ac and bc Axes."""
    _check_modes(labels, layout)
    overlays = R.parse_overlays(overlays)
    st = _style(preset)
    layout = layout or ('separate' if plot3d else 'row')
    pcoords, radii, colors, bonds = R.scene_arrays(result, ball_fraction)
    geom = (pcoords, radii)
    names = ['ab', 'ac', 'bc']
    views = [R.oblique_view(*TILT, base=n) if plot3d else PLANE_VIEWS[n] for n in names]
    scenes = [Scene(pcoords, radii, colors, bonds, v) for v in views]
    obl = None
    if layout == 'grid' or oblique:
        obl = _oblique_matrix(oblique or 'auto', pcoords, radii, bonds)
    figs, axes = [], []
    if layout == 'separate':
        for s, v, n in zip(scenes, views, names):
            ax = plot_molecule(result, v, labels=labels, index_base=index_base, overlays=overlays,
                               shading=shading, ball_fraction=ball_fraction, preset=preset)
            ax.figure.set_label(n)
            figs.append(ax.figure)
            axes.append(ax)
    else:
        fig, axes = _planes_figure(result, scenes, views, names, layout, labels, overlays, shading, index_base,
                                   st, geom, plot3d, obl, colors, bonds)
        figs.append(fig)
    if oblique:
        fig, _ = _oblique_figure(result, obl, labels, overlays, shading, index_base, st, geom,
                                 Scene(pcoords, radii, colors, bonds, obl))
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
