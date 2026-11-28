"""Figures: drawing, overlay geometry, layouts, files and the plot command-line options."""
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.text import Annotation

from conftest import DATA, ROOT
from rotmoments import compute, moments_calc
from rotmoments import render as R
from rotmoments.plot import plot_molecule, plot_result, save_figures, split_plot_name

DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
TOPS = [[1, 2, 3, 4], [5, 6, 7, 8]]


@pytest.fixture(scope='module')
def acet():
    return compute(str(DATA / 'acetaldehyde.xyz'), rotor_atoms=[1, 4, 5, 6])


@pytest.fixture(scope='module')
def dmse():
    return compute(str(DMSE), rotor_atoms=TOPS)


@pytest.fixture(autouse=True)
def close_all():
    yield
    plt.close('all')


def lines_by_gid(ax, gid):
    return [ln for ln in ax.get_lines() if ln.get_gid() == gid]


def test_plot_molecule_draws_into_a_given_axes_without_a_figure(acet):
    fig, ax = plt.subplots()
    n = len(plt.get_fignums())
    out = plot_molecule(acet, 'ac', ax=ax)
    assert out is ax and len(plt.get_fignums()) == n
    labels = [a.get_text() for a in ax.findobj(Annotation) if a.get_text()]
    # atoms that coincide in projection share a label (C0/H3)
    assert sorted(t for lab in labels for t in lab.split('/')) == sorted(
        f'{a.symbol}{i}' for i, a in enumerate(acet.atoms))


def test_plot_molecule_without_axes_makes_a_labeled_figure(acet):
    ax = plot_molecule(acet, 'bc')
    assert ax.figure.get_label() == 'bc'
    assert ax.get_xlabel() == 'b (Å)' and ax.get_ylabel() == 'c (Å)'


def test_plot_result_figure_counts_and_labels(acet):
    figs, axes = plot_result(acet)
    assert [f.get_label() for f in figs] == ['planes'] and len(axes) == 3
    figs, axes = plot_result(acet, layout='separate', oblique=True)
    assert [f.get_label() for f in figs] == ['ab', 'ac', 'bc', 'oblique'] and len(axes) == 3
    figs, axes = plot_result(acet, layout='grid')
    assert len(figs) == 1 and len(figs[0].axes) == 4 and len(axes) == 3
    figs, axes = plot_result(acet, True)
    assert [f.get_label() for f in figs] == ['ab', 'ac', 'bc']


@pytest.mark.parametrize('layout', ['row', 'grid'])
def test_panels_share_one_scale(dmse, layout):
    fig, = plot_result(dmse, layout=layout)[0]
    fig.canvas.draw()
    scales = []
    for ax in fig.axes[:3]:
        pos = ax.get_position()
        xl, yl = ax.get_xlim(), ax.get_ylim()
        sx = pos.width * fig.get_figwidth() / (xl[1] - xl[0])
        sy = pos.height * fig.get_figheight() / (yl[1] - yl[0])
        assert sx == pytest.approx(sy, rel=1e-9)
        scales.append(sx)
    assert scales == pytest.approx([scales[0]] * 3, rel=1e-9)


def collinear(xy, p, u):
    """Largest distance of the points xy from the 2D line through p along u."""
    u = u / np.linalg.norm(u)
    rel = xy - p
    return np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0]).max()


def test_overlay_lines_lie_on_the_rotor_axis_and_rho(dmse):
    figs, axes = plot_result(dmse, layout='separate')
    for name, ax in zip(('ab', 'ac', 'bc'), axes):
        view = R.PLANE_VIEWS[name]
        for n, rot in enumerate(dmse.rotors, 1):
            for key, point, direction in (('axis', rot.axis_point, rot.axis), ('rho', np.zeros(3), rot.rho_direction)):
                runs = lines_by_gid(ax, f'rotor{n}.{key}')
                p, u = (view @ point)[:2], (view @ direction)[:2]
                if np.linalg.norm(u) < 1e-6:
                    continue
                assert runs
                assert max(collinear(np.c_[r.get_xdata(), r.get_ydata()], p, u) for r in runs) < 1e-9


def test_overlay_styles_per_rotor(dmse, acet):
    ax = plot_result(dmse, layout='separate')[1][0]
    a1, a2 = lines_by_gid(ax, 'rotor1.axis')[0], lines_by_gid(ax, 'rotor2.axis')[0]
    r1 = lines_by_gid(ax, 'rotor1.rho')[0]
    assert a1.get_color() == r1.get_color() != a2.get_color()
    assert a1.get_linestyle() == '-' and r1.get_linestyle() == '--'
    one = plot_result(acet, layout='separate')[1][0]
    assert lines_by_gid(one, 'rotor1.axis')[0].get_color() != lines_by_gid(one, 'rotor1.rho')[0].get_color()


def test_hidden_overlay_runs_are_faint(acet):
    ax = plot_result(acet, layout='separate')[1][0]
    alphas = {ln.get_alpha() for ln in lines_by_gid(ax, 'rotor1.axis')}
    assert alphas <= {1.0, 0.28}


def test_principal_lines_replace_zero_spines(acet):
    ax = plot_result(acet, layout='separate')[1][0]
    assert {ln.get_gid() for ln in ax.get_lines()} >= {'principal.a', 'principal.b'}
    ax = plot_result(acet, layout='separate', overlays='none')[1][0]
    assert not ax.get_lines()


def test_legend_angles_and_com_overlay(acet):
    fig, = plot_result(acet, overlays=('axis', 'rho', 'angles', 'com'))[0]
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert re.fullmatch(r'Rotor axis, ∠\(axis, a\) = \d+\.\d°', texts[0])
    ax = fig.axes[0]
    assert lines_by_gid(ax, 'rotor1.com')


def test_label_modes(acet):
    n = len(acet.atoms)
    ax = plot_molecule(acet, 'ab', labels='none')
    assert not [a for a in ax.findobj(Annotation) if a.get_text()]
    ax = plot_molecule(acet, 'ab', labels='inside')
    assert len([a for a in ax.findobj(Annotation) if a.get_text()]) >= n - 1
    ax = plot_molecule(acet, 'ab', index_base=1)
    assert 'C1' in [a.get_text() for a in ax.findobj(Annotation)]


def test_label_text_marks_isotopes(tmp_path):
    res = compute(str(DATA / 'acetaldehyde.xyz'), rotor_atoms=[1, 4, 5, 6], isotopes={0: 13, 4: 2})
    texts = {a.get_text() for a in plot_molecule(res, 'ab', labels='all').findobj(Annotation)}
    assert '$^{13}$C0' in texts and 'D4' in texts


def test_auto_labels_every_atom_in_some_panel(dmse):
    fig, = plot_result(dmse)[0]
    seen = set()
    for ax in fig.axes:
        for a in ax.findobj(Annotation):
            seen.update(re.findall(r'[A-Za-z]+(\d+)', a.get_text()))
    assert seen >= {str(i) for i in range(len(dmse.atoms))}


def test_label_font_has_a_floor(acet):
    fig, = plot_result(acet, preset='single')[0]
    sizes = {a.get_fontsize() for ax in fig.axes for a in ax.findobj(Annotation) if a.get_text()}
    assert min(sizes) >= R.MIN_LABEL_FONT


def test_unknown_options_raise(acet):
    with pytest.raises(ValueError, match='preset'):
        plot_result(acet, preset='huge')
    with pytest.raises(ValueError, match='overlay'):
        plot_result(acet, overlays='axis,bogus')
    with pytest.raises(ValueError, match='label'):
        plot_result(acet, labels='some')
    with pytest.raises(ValueError, match='layout'):
        plot_result(acet, layout='stack')


def test_save_figures_names_files_by_figure_label(acet, tmp_path):
    figs, _ = plot_result(acet, oblique=(-30, 25))
    paths = save_figures(figs, str(tmp_path / 'm'), formats=('png', 'pdf', 'svg'))
    assert sorted(p.split('/')[-1] for p in paths) == sorted(
        f'm-{s}.{e}' for s in ('planes', 'oblique') for e in ('png', 'pdf', 'svg'))
    assert all((tmp_path / p.split('/')[-1]).stat().st_size > 0 for p in paths)
    # the caller's list order does not matter
    paths = save_figures(figs[::-1], str(tmp_path / 'r'))
    assert sorted(p.split('/')[-1] for p in paths) == ['r-oblique.png', 'r-planes.png']


def test_vector_outputs_contain_no_raster(acet, tmp_path):
    figs, _ = plot_result(acet)
    save_figures(figs, str(tmp_path / 'v'), formats=('pdf', 'svg'), transparent=True)
    assert b'/Subtype /Image' not in (tmp_path / 'v-planes.pdf').read_bytes()
    assert '<image' not in (tmp_path / 'v-planes.svg').read_text()


def test_png_dpi_sets_the_pixel_size(acet, tmp_path):
    figs, _ = plot_result(acet)
    save_figures(figs, str(tmp_path / 'd'), dpi=100)
    save_figures(figs, str(tmp_path / 'e'), dpi=200)
    import matplotlib.image as mpimg
    h1 = mpimg.imread(tmp_path / 'd-planes.png').shape
    h2 = mpimg.imread(tmp_path / 'e-planes.png').shape
    assert h1[1] == round(7.0 * 100) and h2[1] == 2 * h1[1]


def test_split_plot_name():
    assert split_plot_name('out/name.pdf') == ('out/name', 'pdf')
    assert split_plot_name('name.PNG') == ('name', 'png')
    assert split_plot_name('name.v2') == ('name.v2', None)


def test_moments_calc_returns_the_combined_figure(acet, tmp_path):
    xyz = DATA / 'acetaldehyde.xyz'
    _, figs, axes = moments_calc(str(xyz), rotor_atoms=[1, 4, 5, 6], quiet=True, nooutfile=True,
                                 plotfile=str(tmp_path / 'q'), plot_oblique=True, plot_formats=('png',))
    assert [f.get_label() for f in figs] == ['planes', 'oblique'] and len(axes) == 3
    assert (tmp_path / 'q-planes.png').exists() and (tmp_path / 'q-oblique.png').exists()


# ------------------------------------------------------------------------ CLI
def run(tmp_path, *args, check=True):
    shutil.copy(DATA / 'acetaldehyde.xyz', tmp_path / 'acet.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), 'acet.xyz', '-q', '-d', *args]
    return subprocess.run(cmd, cwd=tmp_path, check=check, capture_output=True, text=True)


def names(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.suffix in ('.png', '.pdf', '.svg'))


def test_cli_default_writes_planes(tmp_path):
    run(tmp_path, '-r', '1,4,5,6')
    assert names(tmp_path) == ['acet-planes.png']


def test_cli_separate_oblique_and_formats(tmp_path):
    run(tmp_path, '--plot-layout', 'separate', '--oblique', '--plot-format', 'png,pdf')
    assert names(tmp_path) == sorted(f'acet-{s}.{e}' for s in ('ab', 'ac', 'bc', 'oblique') for e in ('png', 'pdf'))


def test_cli_fixed_oblique_view_and_grid(tmp_path):
    run(tmp_path, '--oblique-view=-30,25', '--plot-layout', 'grid', '--plot-overlays', 'none', '--plot-labels', 'inside')
    assert names(tmp_path) == ['acet-oblique.png', 'acet-planes.png']


def test_cli_plot_name_extension_sets_the_format(tmp_path):
    run(tmp_path, '-p', 'fig.pdf')
    assert names(tmp_path) == ['fig-planes.pdf']


def test_cli_3d_keeps_the_panel_names(tmp_path):
    run(tmp_path, '-3d', '-r', '1,4,5,6')
    assert names(tmp_path) == ['acet-ab.png', 'acet-ac.png', 'acet-bc.png']


def test_cli_one_based_labels_and_dpi_and_transparent(tmp_path):
    run(tmp_path, '--one-based', '-r', '2,5,6,7', '--dpi', '50', '--transparent', '--plot-preset', 'single')
    assert names(tmp_path) == ['acet-planes.png']


@pytest.mark.parametrize('bad,msg', [(['--plot-preset', 'huge'], 'preset'),
                                     (['--plot-overlays', 'axis,bogus'], 'overlay'),
                                     (['--plot-format', 'gif'], 'format'),
                                     (['--oblique-view', 'x'], 'oblique'),
                                     (['--oblique-view=1,2,3'], 'oblique'),
                                     (['-p', 'y.pdf', '--plot-format', 'png'], 'pdf'),
                                     (['-3d', '--plot-layout', 'grid'], 'grid'),
                                     (['--plot-shading', 'matte'], 'shading'),
                                     (['--dpi', '0'], 'dpi'),
                                     (['--plot-layout', 'stack'], 'layout')])
def test_cli_rejects_bad_plot_options(tmp_path, bad, msg):
    r = run(tmp_path, *bad, check=False)
    assert r.returncode == 2 and msg in r.stderr
    assert names(tmp_path) == []


def test_cli_plot_options_conflict_with_no_plots(tmp_path):
    r = run(tmp_path, '-s', '--plot-preset', 'single', check=False)
    assert r.returncode == 2 and '-s' in r.stderr and '--plot-preset' in r.stderr


def test_cli_oblique_is_a_flag_and_the_view_takes_a_negative_azimuth_with_a_space(tmp_path):
    run(tmp_path, '--oblique', '--plot-format', 'pdf')
    assert names(tmp_path) == ['acet-oblique.pdf', 'acet-planes.pdf']
    for f in tmp_path.glob('*.pdf'):
        f.unlink()
    run(tmp_path, '--oblique-view', '-30,25', '-p', 'fig')
    assert names(tmp_path) == ['fig-oblique.png', 'fig-planes.png']


def test_cli_oblique_does_not_swallow_the_filename(tmp_path):
    shutil.copy(DATA / 'acetaldehyde.xyz', tmp_path / 'acet.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), '-q', '-d', '--oblique', 'acet.xyz']
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert names(tmp_path) == ['acet-oblique.png', 'acet-planes.png']


def test_cli_agreeing_plot_name_and_format_is_allowed(tmp_path):
    run(tmp_path, '-p', 'y.pdf', '--plot-format', 'png,pdf')
    assert names(tmp_path) == ['y-planes.pdf', 'y-planes.png']


def test_cli_plot_shading_option(tmp_path):
    run(tmp_path, '--plot-shading', 'highlight')
    assert names(tmp_path) == ['acet-planes.png']


def test_cli_batch_warns_that_plot_options_have_no_effect_without_a_folder(tmp_path):
    r = run(tmp_path, '-a', 'H', '--plot-preset', 'single', '-3d')
    assert 'warning' in r.stderr and '--plot-preset' in r.stderr and '-3d' in r.stderr
    assert names(tmp_path) == []
    r = run(tmp_path, '-a', 'H')
    assert 'plot options' not in r.stderr


# ------------------------------------------------------------ shading, aspect, layout
def collection(ax):
    return ax.collections[0]


def flat_parts(acet):
    """(vertices, face, edge, linewidth) of every patch of the flat default, and the atom count."""
    col = collection(plot_result(acet, layout='separate')[1][0])
    parts = list(zip((p.vertices for p in col.get_paths()), col.get_facecolor(), col.get_edgecolor(),
                     col.get_linewidth()))
    return parts, len(acet.atoms)


def test_flat_balls_are_flat_and_sticks_have_a_darker_body_and_a_stripe(acet):
    from matplotlib import colors as mcolors
    parts, n = flat_parts(acet)
    balls = [x for x in parts if len(x[0]) > 5]
    quads = [x for x in parts if len(x[0]) in (4, 5)]
    assert len(balls) == n and len(quads) % 2 == 0
    want = {tuple(np.round(mcolors.to_rgba(a.color), 6)) for a in acet.atoms}
    assert {tuple(np.round(f, 6)) for _, f, _, _ in balls} == want            # flat fill
    for _, f, e, w in balls:
        assert e[3] > 0 and abs(w - 0.4) < 1e-9
    bodies, stripes = quads[0::2], quads[1::2]
    elem = [np.asarray(mcolors.to_rgb(a.color)) for a in acet.atoms]
    for _, f, e, w in bodies:
        base = next(c for c in elem if np.allclose(f[:3], 0.8 * c, atol=1e-6))    # darker than the element color
        assert np.allclose(e[:3], 0.45 * base, atol=1e-6) and abs(w - 0.35) < 1e-9
    for _, f, e, _ in stripes:
        assert e[3] == 0 and any(np.allclose(f[:3], 0.65 * c + 0.35, atol=1e-6) for c in elem)


def test_flat_sticks_are_stroked_on_all_four_sides_except_between_like_atoms(acet):
    parts, n = flat_parts(acet)
    quads = [x for x in parts if len(x[0]) in (4, 5)]
    bodies = quads[0::2]
    assert all(e[3] > 0 for _, f, e, w in bodies)
    open_ = [v for v, f, e, w in bodies if len(v) == 4]
    closed = [v for v, f, e, w in bodies if len(v) == 5]
    assert closed and all(np.allclose(v[0], v[-1]) for v in closed)   # stroked all around
    # acetaldehyde's one C-C bond: both halves leave the midpoint cap unstroked
    assert len(open_) == 2
    mids = [0.5 * (v[0] + v[-1]) for v in open_]
    assert np.allclose(mids[0], mids[1], atol=1e-9)


def test_flat_stripe_side_follows_the_light(acet):
    parts, n = flat_parts(acet)
    quads = [v for v, f, e, w in parts if len(v) in (4, 5)]
    seen = 0
    for b, s in zip(quads[0::2], quads[1::2]):
        d = b[1] - b[0]
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        side = (s[:4].mean(0) - b[:4].mean(0)) @ nrm
        # a stick drawn in the screen plane is lit on the side facing the light's projection
        if abs(R.LIGHT @ nrm) > 0.9 * np.linalg.norm(R.LIGHT):
            assert side * (R.LIGHT @ nrm) > 0
            seen += 1
    assert seen


def test_edge_width_scales_with_the_preset(acet):
    w = {}
    for preset in ('single', 'double', 'screen'):
        col = collection(plot_result(acet, layout='separate', preset=preset)[1][0])
        w[preset] = float(col.get_linewidth()[0])
    assert w['single'] < w['double'] < w['screen'] and w['single'] <= 0.35


@pytest.mark.parametrize('shading', ['layers', 'highlight'])
def test_shaded_options_draw_more_patches_than_flat(acet, shading):
    flat = len(collection(plot_result(acet, layout='separate')[1][0]).get_paths())
    shaded = len(collection(plot_result(acet, layout='separate', shading=shading)[1][0]).get_paths())
    assert shaded > flat
    with pytest.raises(ValueError, match='shading'):
        plot_result(acet, shading='matte')


def test_spokes_are_drawn_above_the_molecule_and_faint_behind_it(dmse):
    from rotmoments import render as Rr
    fig = plot_result(dmse, oblique=True)[0][-1]
    ax = fig.axes[0]
    spokes = [ln for ln in ax.get_lines() if (ln.get_gid() or '').startswith('principal')]
    assert spokes and all(ln.get_zorder() > collection(ax).get_zorder() for ln in spokes)
    assert {ln.get_alpha() for ln in spokes} <= {1.0, 0.28}
    assert 0.28 in {ln.get_alpha() for ln in spokes}
    # a run drawn at full strength is never behind a ball
    pc, radii, colors, bonds = Rr.scene_arrays(dmse)
    sc = Rr.Scene(pc, radii, colors, bonds, Rr.auto_view(pc, radii, bonds))
    for ln in spokes:
        if ln.get_alpha() == 1.0:
            pts = np.c_[ln.get_xdata(), ln.get_ydata()]
            d2 = ((pts[:, None] - sc.s[None, :, :2]) ** 2).sum(2)
            over = (d2 < sc.r ** 2 * 0.9).any(1)
            if over.any():
                depth = np.c_[pts[over], np.full(over.sum(), 1e3)]
                assert not sc.hidden(depth).any()


def test_every_panel_has_equal_aspect_and_zooming_keeps_round_balls(acet):
    figs, axes = plot_result(acet, layout='grid', oblique=True)
    for ax in figs[0].axes + figs[1].axes:
        assert ax.get_aspect() == 1.0
    ax = axes[0]
    fig = ax.figure
    ax.set_xlim(-6, 6)
    fig.canvas.draw()
    pos = ax.get_position()
    sx = pos.width * fig.get_figwidth() / 12
    yl = ax.get_ylim()
    sy = pos.height * fig.get_figheight() / (yl[1] - yl[0])
    assert sx == pytest.approx(sy, rel=1e-6)


def test_overlay_lines_extend_beyond_the_initial_limits_and_are_clipped_by_the_axes(acet):
    ax = plot_result(acet, layout='separate')[1][0]
    xl = ax.get_xlim()
    line = [ln for ln in ax.get_lines() if ln.get_gid() == 'principal.a'][0]
    assert min(line.get_xdata()) < xl[0] - 1 and max(line.get_xdata()) > xl[1] + 1
    assert line.get_clip_on()


def test_single_preset_legend_wraps_inside_the_figure(dmse):
    for overlays in (('principal', 'axis', 'rho', 'angles'), ('axis', 'rho')):
        fig = plot_result(dmse, preset='single', overlays=overlays)[0][0]
        fig.canvas.draw()
        box, fb = fig.legends[0].get_window_extent(), fig.bbox
        assert box.x0 >= fb.x0 - 1 and box.x1 <= fb.x1 + 1 and box.y0 >= fb.y0 - 1 and box.y1 <= fb.y1 + 1
    fig = plot_result(dmse, preset='single', overlays=('axis', 'rho', 'angles'))[0][0]
    assert fig.legends[0]._ncols <= 2
    one = compute(str(DATA / 'acetaldehyde.xyz'), rotor_atoms=[1, 4, 5, 6])
    fig = plot_result(one, preset='single', overlays=('axis', 'rho', 'angles'))[0][0]
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    assert box.x1 <= fig.bbox.x1 + 1 and box.x0 >= fig.bbox.x0 - 1
    assert fig.legends[0]._ncols == 1


def test_single_preset_labels_stay_inside_their_axes(acet):
    fig = plot_result(acet, preset='single', labels='all')[0][0]
    fig.canvas.draw()
    for ax in fig.axes:
        ab = ax.get_window_extent()
        for a in ax.findobj(Annotation):
            if a.get_text():
                b = a.get_window_extent()
                assert b.x0 >= ab.x0 - 1 and b.x1 <= ab.x1 + 1 and b.y0 >= ab.y0 - 1 and b.y1 <= ab.y1 + 1


def chain(tmp_path, n=66):
    """Zigzag alkane C_n H_(2n+2) along x."""
    cc, ang = 1.53, np.radians(109.5 / 2)
    carbons = [[i * cc * np.sin(ang), (i % 2) * cc * np.cos(ang), 0.0] for i in range(n)]
    hydrogens = []
    for i, c in enumerate(carbons):
        sgn = 1 if i % 2 else -1
        hydrogens += [[c[0], c[1] + sgn * 0.63, c[2] + 0.89], [c[0], c[1] + sgn * 0.63, c[2] - 0.89]]
    hydrogens.append([carbons[0][0] - 1.0, carbons[0][1] - 0.3, 0.0])
    hydrogens.append([carbons[-1][0] + 1.0, carbons[-1][1] + (0.3 if (n - 1) % 2 else -0.3), 0.0])
    lines = [f'{n + len(hydrogens)}', 'alkane']
    lines += [f'C {x:.5f} {y:.5f} {z:.5f}' for x, y, z in carbons]
    lines += [f'H {x:.5f} {y:.5f} {z:.5f}' for x, y, z in hydrogens]
    path = tmp_path / 'chain.xyz'
    path.write_text('\n'.join(lines) + '\n')
    return compute(str(path))


def test_elongated_molecule_uses_the_grid_unless_a_layout_is_named(tmp_path):
    res = chain(tmp_path)
    figs, axes = plot_result(res)
    assert len(figs) == 1 and len(figs[0].axes) == 4
    figs, axes = plot_result(res, layout='row')
    assert len(figs[0].axes) == 3


def test_elongated_molecule_has_few_ticks_and_a_bounded_label_count(tmp_path):
    res = chain(tmp_path)
    fig = plot_result(res)[0][0]
    fig.canvas.draw()
    for ax in fig.axes[:3]:
        assert len(ax.get_xticks()) <= 20 and len(ax.get_yticks()) <= 20
        for t in list(ax.get_xticks()) + list(ax.get_yticks()):
            assert t == round(t)
    labeled = {int(i) for ax in fig.axes for a in ax.findobj(Annotation)
               for i in re.findall(r'[A-Za-z]+(\d+)', a.get_text())}
    assert len(labeled) < len(res.atoms)                       # a crowded atom may stay unlabeled


def test_separate_figures_share_one_scale_and_the_combined_label_selection(dmse):
    figs, axes = plot_result(dmse, layout='separate')
    assert [f.get_label() for f in figs] == ['ab', 'ac', 'bc']
    scales = []
    for fig, ax in zip(figs, axes):
        fig.canvas.draw()
        pos = ax.get_position()
        xl = ax.get_xlim()
        scales.append(pos.width * fig.get_figwidth() / (xl[1] - xl[0]))
    assert scales == pytest.approx([scales[0]] * 3, rel=1e-9)
    combined = plot_result(dmse, layout='row')[0][0]
    want = [sorted(a.get_text() for a in ax.findobj(Annotation) if a.get_text()) for ax in combined.axes[:3]]
    got = [sorted(a.get_text() for a in ax.findobj(Annotation) if a.get_text()) for ax in axes]
    assert got == want


def test_grid_with_3d_is_refused_and_the_oblique_cell_has_a_title(acet):
    with pytest.raises(ValueError, match='grid'):
        plot_result(acet, plot3d=True, layout='grid')
    fig = plot_result(acet, layout='grid')[0][0]
    assert 'oblique' in [ax.get_title() for ax in fig.axes]
