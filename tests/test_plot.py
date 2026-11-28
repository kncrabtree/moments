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
    run(tmp_path, '--oblique=-30,25', '--plot-layout', 'grid', '--plot-overlays', 'none', '--plot-labels', 'inside')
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
                                     (['--oblique', 'x'], 'oblique'),
                                     (['--dpi', '0'], 'dpi'),
                                     (['--plot-layout', 'stack'], 'layout')])
def test_cli_rejects_bad_plot_options(tmp_path, bad, msg):
    r = run(tmp_path, *bad, check=False)
    assert r.returncode == 2 and msg in r.stderr
    assert names(tmp_path) == []


def test_cli_plot_options_conflict_with_no_plots(tmp_path):
    r = run(tmp_path, '-s', '--plot-preset', 'single', check=False)
    assert r.returncode == 2 and '-s' in r.stderr and '--plot-preset' in r.stderr
