"""The numpy-only renderer: views, scenes, occlusion, labels and layouts."""
import subprocess
import sys

import numpy as np
import pytest

from conftest import DATA, ROOT, random_rotation, read_xyz, write_xyz
from rotmoments import Atom, compute
from rotmoments import render as R

ACET = (DATA / 'acetaldehyde.xyz', [1, 4, 5, 6])
ALA = (DATA / 'ac-ala-ome.xyz', [0, 1, 2, 3])
DMSE = (ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz', [[1, 2, 3, 4], [5, 6, 7, 8]])
CASES = [ACET, ALA, DMSE]


def arrays(case):
    res = compute(str(case[0]), rotor_atoms=case[1])
    return res, *R.scene_arrays(res)


@pytest.fixture(scope='module', params=range(len(CASES)), ids=['acetaldehyde', 'ac-ala-ome', 'dmse'])
def mol(request):
    return arrays(CASES[request.param])


def test_importing_the_renderer_does_not_import_matplotlib():
    code = (f'import sys; sys.path.insert(0, {str(ROOT / "src")!r})\n'
            'import rotmoments, rotmoments.render, rotmoments.plot\n'
            "assert 'matplotlib' not in sys.modules\n")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_plane_views_are_right_handed_with_the_documented_viewer():
    for name, view in R.PLANE_VIEWS.items():
        assert np.linalg.det(view) == pytest.approx(1)
    # viewer on +c, -b, +a
    assert R.PLANE_VIEWS['ab'][2] == pytest.approx([0, 0, 1])
    assert R.PLANE_VIEWS['ac'][2] == pytest.approx([0, -1, 0])
    assert R.PLANE_VIEWS['bc'][2] == pytest.approx([1, 0, 0])
    assert R.plane_name(R.PLANE_VIEWS['ac']) == 'ac'
    assert R.plane_name(R.oblique_view()) is None


@pytest.mark.parametrize('azim,elev,base', [(-30, 25, 'ab'), (-15, 20, 'ac'), (40, -10, 'bc')])
def test_oblique_views_are_rotations(azim, elev, base):
    view = R.oblique_view(azim, elev, base)
    assert view @ view.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(view) == pytest.approx(1)


def test_projected_in_plane_distances_are_true(mol):
    res, pc, radii, colors, bonds = mol
    for name in ('ab', 'ac', 'bc'):
        sc = R.Scene(pc, radii, colors, bonds, R.PLANE_VIEWS[name])
        k = 'abc'.index(name[0]), 'abc'.index(name[1])
        w = 3 - sum(k)                       # the dropped axis
        flat = np.flatnonzero(np.abs(pc[:, w]) < 1e-3)
        if len(flat) < 2:
            continue
        d3 = np.linalg.norm(pc[flat][:, None] - pc[flat][None], axis=2)
        d2 = np.linalg.norm(sc.s[flat][:, None, :2] - sc.s[flat][None, :, :2], axis=2)
        assert d2 == pytest.approx(d3, abs=1e-3)


def test_plane_view_depth_follows_c_minus_b_a(mol):
    res, pc, radii, colors, bonds = mol
    for name, col, sign in (('ab', 2, 1), ('ac', 1, -1), ('bc', 0, 1)):
        sc = R.Scene(pc, radii, colors, bonds, R.PLANE_VIEWS[name])
        assert sc.s[:, 2] == pytest.approx(sign * pc[:, col])


def test_auto_view_keeps_off_the_axes_and_is_a_rotation(mol):
    res, pc, radii, colors, bonds = mol
    view = R.auto_view(pc, radii, bonds)
    assert np.linalg.det(view) == pytest.approx(1)
    n = view[2]
    assert np.all(np.degrees(np.arccos(np.abs(n))) >= R.MIN_AXIS_ANGLE - 1e-9)


def test_auto_view_ignores_atom_order(rng):
    res, pc, radii, colors, bonds = arrays(ALA)
    base = R.auto_view(pc, radii, bonds)
    for _ in range(3):
        p = rng.permutation(len(pc))
        assert np.array_equal(R.auto_view(pc[p], radii[p], bonds[np.ix_(p, p)]), base)


def test_auto_view_ignores_input_orientation(tmp_path, rng):
    syms, coords = read_xyz(ALA[0])
    coords = np.asarray(coords)
    views = []
    for rot in (np.eye(3), random_rotation(rng), random_rotation(rng)):
        path = write_xyz(tmp_path / 'x.xyz', syms, coords @ rot.T + rng.normal(size=3))
        res = compute(path, rotor_atoms=ALA[1])
        pc, radii, colors, bonds = R.scene_arrays(res)
        views.append(R.auto_view(pc, radii, bonds))
    assert views[1] == pytest.approx(views[0], abs=1e-9)
    assert views[2] == pytest.approx(views[0], abs=1e-9)


def test_half_bonds_leave_the_ball_surface_and_split_at_the_visible_midpoint(mol):
    res, pc, radii, colors, bonds = mol
    view = R.oblique_view(-30, 25)
    sc = R.Scene(pc, radii, colors, bonds, view)
    assert len(sc.hb_atom) > 0
    half = len(sc.hb_atom) // 2
    for h in range(len(sc.hb_atom)):
        i = sc.hb_atom[h]
        start = sc.hb_start[h]
        # the stick axis leaves the ball where the stick's edge (radius rho) meets the surface
        axis = sc.hb_end[h] - start
        rel = start - sc.s[i]
        along = rel @ (axis / np.linalg.norm(axis))
        assert along == pytest.approx(np.sqrt(sc.r[i] ** 2 - R.STICK_RADIUS ** 2), abs=1e-9)
        assert np.hypot(along, R.STICK_RADIUS) == pytest.approx(sc.r[i], abs=1e-9)
        assert np.linalg.norm(rel) == pytest.approx(along, abs=1e-9)
    # the two halves of a bond meet at one point and have equal visible length
    for h in range(half):
        assert sc.hb_end[h] == pytest.approx(sc.hb_end[h + half])
        li = np.linalg.norm(sc.hb_end[h] - sc.hb_start[h])
        lj = np.linalg.norm(sc.hb_end[h + half] - sc.hb_start[h + half])
        assert li == pytest.approx(lj, abs=1e-9)


def test_touching_balls_have_no_stick():
    pc = np.array([[0, 0, 0], [0.3, 0, 0], [2.0, 0, 0]], float)
    radii = np.array([0.2, 0.2, 0.2])
    bonds = np.zeros((3, 3), bool)
    bonds[0, 1] = bonds[1, 0] = bonds[1, 2] = bonds[2, 1] = True
    sc = R.Scene(pc, radii, ['k'] * 3, bonds, np.eye(3))
    assert sorted(set(sc.hb_atom.tolist())) == [1, 2]       # only the 1-2 bond has sticks
    assert len(sc.hb_atom) == 2


def test_painter_order_puts_each_half_bond_between_its_balls(mol, rng):
    res, pc, radii, colors, bonds = mol
    n = len(pc)
    for _ in range(5):
        view = random_rotation(rng)
        sc = R.Scene(pc, radii, colors, bonds, view)
        rank = np.empty(len(sc.order), int)
        rank[sc.order] = np.arange(len(sc.order))
        m = len(sc.hb_atom)
        for h in range(m):
            i = sc.hb_atom[h]
            other = sc.hb_atom[(h + m // 2) % m]
            uz = sc.hb_end[h][2] - sc.hb_start[h][2]
            if abs(uz) < 1e-6:
                continue
            lo, hi = sorted((rank[i], rank[other]))
            assert lo < rank[n + h] < hi, (h, uz)


def test_hidden_points_behind_and_in_front_of_a_ball():
    sc = R.Scene(np.array([[0.0, 0, 0], [3.0, 0, 0]]), np.array([0.4, 0.4]), ['k', 'k'],
                 np.zeros((2, 2), bool), np.eye(3))
    behind = np.array([[0.1, 0.0, -0.1], [0.1, 0.0, 0.5], [0.5, 0.0, -1.0], [0.0, 0.0, 0.0]])
    assert sc.hidden(behind).tolist() == [True, False, False, True]
    assert not sc.hidden(np.array([[0.0, 0.0, 0.41]]))[0]       # just in front of the center
    assert sc.hidden(np.array([[0.0, 0.0, 0.39]]))[0]           # just behind the front surface


def test_hidden_points_behind_and_in_front_of_a_stick():
    pc = np.array([[0.0, 0, 0], [3.0, 0, 0]])
    bonds = np.array([[0, 1], [1, 0]], bool)
    sc = R.Scene(pc, np.array([0.3, 0.3]), ['k', 'k'], bonds, np.eye(3))
    mid = np.array([[1.5, 0.0, -0.5], [1.5, 0.0, 0.5], [1.5, 0.2, -0.5]])
    assert sc.hidden(mid).tolist() == [True, False, False]


def test_a_line_through_an_atom_is_hidden_only_inside_the_disc():
    sc = R.Scene(np.array([[0.0, 0, 0]]), np.array([0.4]), ['k'], np.zeros((1, 1), bool), np.eye(3))
    # along x through the atom center at the ball's mid depth
    runs = R.line_runs(sc, [0, 0, 0], [1, 0, 0], (-2, 2), (-1, 1))
    hidden_x = np.concatenate([r[:, 0] for r, h in runs if h])
    shown_x = np.concatenate([r[:, 0] for r, h in runs if not h])
    assert hidden_x.min() > -0.41 and hidden_x.max() < 0.41
    assert np.all(np.abs(shown_x) > 0.39)


def test_a_line_along_the_view_direction_is_one_point():
    sc = R.Scene(np.array([[0.0, 0, 0]]), np.array([0.4]), ['k'], np.zeros((1, 1), bool), np.eye(3))
    runs = R.line_runs(sc, [1.0, 0.5, 0], [0, 0, 1], (-2, 2), (-1, 1))
    assert len(runs) == 1 and runs[0][0].shape == (1, 2)


def test_atom_labels():
    assert R.atom_label(Atom('C'), 0) == 'C0'
    assert R.atom_label(Atom('C', 12), 3) == 'C3'
    assert R.atom_label(Atom('C', 13), 1) == '$^{13}$C1'
    assert R.atom_label(Atom('O', 18), 2, base=1) == '$^{18}$O3'
    assert R.atom_label(Atom('H', 2), 4) == 'D4'
    assert R.atom_label(Atom('H', 3), 4, base=1) == 'T5'
    assert R.atom_label(Atom('Cl', 37), 4) == '$^{37}$Cl4'


def test_coincident_atoms_share_one_label():
    pc = np.array([[0.0, 0, 1], [0.05, 0, -1], [3, 0, 0]])
    sc = R.Scene(pc, np.full(3, 0.3), ['k'] * 3, np.zeros((3, 3), bool), np.eye(3))
    groups = R.label_groups(sc, ['H0', 'H1', 'C2'])
    assert sorted(g[2] for g in groups) == ['C2', 'H0/H1']
    lead = [g for g in groups if g[2] == 'H0/H1'][0]
    assert lead[0] == 0 and lead[1] == (0, 1)       # the nearer atom leads


def plan_panels(res, pc, radii, colors, bonds, k=72 * 0.3, font=6.0):
    texts = [R.atom_label(a, i) for i, a in enumerate(res.atoms)]
    plans = []
    for name in ('ab', 'ac', 'bc'):
        sc = R.Scene(pc, radii, colors, bonds, R.PLANE_VIEWS[name])
        lo, hi = sc.extent(R.PAD + R.LABEL_PAD)
        lines = [(a * k, b * k) for a, b in R.overlay_segments(sc, res)]
        plans.append(R.place_labels(sc, R.label_groups(sc, texts), k, font, (lo[0], hi[0]), (lo[1], hi[1]), lines))
    return plans


def test_auto_labels_every_atom_in_some_panel(mol):
    res, pc, radii, colors, bonds = mol
    plans = plan_panels(res, pc, radii, colors, bonds)
    keep = R.select_labels(plans, len(pc))
    for atom in range(len(pc)):
        assert any(lead in keep[n] and atom in p.members
                   for n, panel in enumerate(plans) for p in panel for lead in [p.lead]), atom
    # crowded views drop something while uncrowded ones keep everything
    assert sum(len(kp) for kp in keep) <= sum(len(p) for p in plans)


def test_labels_are_placed_beside_the_ball_not_on_it(mol):
    res, pc, radii, colors, bonds = mol
    k = 72 * 0.3
    for panel in plan_panels(res, pc, radii, colors, bonds, k=k):
        for p in panel:
            assert np.linalg.norm(p.offset) > radii[p.lead] * k


def test_plan_for_the_largest_example_is_fast():
    import time
    res, pc, radii, colors, bonds = arrays(ALA)
    plan_panels(res, pc, radii, colors, bonds)
    t = time.perf_counter()
    plan_panels(res, pc, radii, colors, bonds)
    assert time.perf_counter() - t < 0.2


def test_parse_overlays():
    assert R.parse_overlays('principal,axis') == ('principal', 'axis')
    assert R.parse_overlays('none') == ()
    with pytest.raises(ValueError, match='unknown overlay'):
        R.parse_overlays('axis,bogus')


def test_row_layout_shares_one_scale_and_fits_the_width():
    ext = [(np.array([-3.0, -1.0]), np.array([3.0, 1.0])),
           (np.array([-3.0, -2.0]), np.array([3.0, 2.0])),
           (np.array([-1.0, -2.0]), np.array([1.0, 2.0]))]
    m = R.margins(8.0, 1)
    scale, fig_h, rects, limits = R.row_layout(ext, 7.0, m)
    assert rects[-1][0] + rects[-1][2] + m['right'] == pytest.approx(7.0)
    for (lo, hi), (x0, y0, w, h), (xl, yl) in zip(ext, rects, limits):
        assert w / (xl[1] - xl[0]) == pytest.approx(scale)
        assert h / (yl[1] - yl[0]) == pytest.approx(scale)
    assert fig_h == pytest.approx(4.0 * scale + m['top'] + m['bottom'])


def test_grid_layout_has_equal_scale_and_shared_axes():
    ab = (np.array([-4.0, -1.0]), np.array([4.0, 1.5]))
    ac = (np.array([-4.5, -2.0]), np.array([4.0, 2.0]))
    bc = (np.array([-1.0, -2.5]), np.array([1.5, 2.2]))
    m = R.margins(8.0, 1)
    scale, fig_h, rects, limits = R.grid_layout(ab, ac, bc, 7.0, m)
    assert limits[0][0] == limits[1][0]                    # a shared
    assert limits[1][1] == limits[2][1]                    # c shared
    for (x0, y0, w, h), (xl, yl) in zip(rects[:3], limits):
        assert w / (xl[1] - xl[0]) == pytest.approx(scale)
        assert h / (yl[1] - yl[0]) == pytest.approx(scale)
    assert rects[3][2] >= rects[3][3] - 1e-12              # fourth cell at least as wide as tall
    assert max(r[0] + r[2] for r in rects) + m['right'] == pytest.approx(7.0)


def test_fit_limits_gives_equal_scale():
    lo, hi = R.fit_limits([0, 0], [4, 1], 2.0, 2.0)
    assert hi - lo == pytest.approx([4, 4])
    lo, hi = R.fit_limits([0, 0], [1, 4], 2.0, 1.0)
    assert (hi - lo)[0] / (hi - lo)[1] == pytest.approx(2.0)


def shine_of(p3, q3):
    got = R.stick_shine(p3, q3)
    return None if got is None else got[1]


def test_stick_shine_is_independent_of_end_order_and_atom_order(mol, rng):
    res, pc, radii, colors, bonds = mol
    n = len(pc)
    for _ in range(3):
        view = random_rotation(rng)
        sc = R.Scene(pc, radii, colors, bonds, view)
        m = len(sc.hb_atom) // 2
        for h in range(m):
            first = shine_of(sc.hb_start[h], sc.hb_end[h])
            second = shine_of(sc.hb_start[h + m], sc.hb_end[h + m])
            assert first == pytest.approx(second, abs=1e-9)
            assert shine_of(sc.hb_end[h], sc.hb_start[h]) == pytest.approx(first, abs=1e-9)
            assert np.linalg.norm(first) <= 1 + 1e-9
        perm = np.arange(n)[::-1]
        sc2 = R.Scene(pc[perm], radii[perm], [colors[i] for i in perm], bonds[np.ix_(perm, perm)], view)
        got = sorted(tuple(np.round(shine_of(a, b), 9)) for a, b in zip(sc2.hb_start, sc2.hb_end))
        want = sorted(tuple(np.round(shine_of(a, b), 9)) for a, b in zip(sc.hb_start, sc.hb_end))
        assert np.allclose(got, want, atol=1e-8)


def test_stick_shine_varies_continuously_with_the_stick_direction():
    # in-plane sticks turned through a full circle: neighbors differ by a small step
    angles = np.radians(np.arange(0, 360, 2.0))
    shines = np.array([shine_of(np.zeros(3), [np.cos(a), np.sin(a), 0]) for a in angles])
    steps = np.linalg.norm(np.diff(np.vstack([shines, shines[:1]]), axis=0), axis=1)
    assert steps.max() < 0.1
    # tilting toward the viewer also changes the offset smoothly
    for tilt in np.radians([0, 30, 60, 85]):
        sh = np.array([shine_of(np.zeros(3), [np.cos(tilt) * np.cos(a), np.cos(tilt) * np.sin(a), np.sin(tilt)])
                       for a in angles])
        assert np.linalg.norm(np.diff(np.vstack([sh, sh[:1]]), axis=0), axis=1).max() < 0.15


def test_stick_shine_offset_is_toward_the_light_and_zero_along_it():
    # a horizontal stick is lit from above (the light has positive y), a vertical one from the left
    assert shine_of(np.zeros(3), [1, 0, 0])[1] > 0.3
    assert shine_of(np.zeros(3), [0, 1, 0])[0] < -0.3
    # a stick along the 3D light direction has no lit side; one along the view has no stripe at all
    assert shine_of(np.zeros(3), R.LIGHT3) == pytest.approx([0, 0], abs=1e-12)
    assert R.stick_shine(np.zeros(3), [0, 0, 1]) is None
    # the offset follows the light's component across the stick, whatever the tilt
    n, off = R.stick_shine(np.zeros(3), [1, 0, 0.7])
    assert off @ n > 0 and abs(off @ np.array([1, 0])) < 1e-12


def test_light_is_a_unit_vector_in_front_of_the_molecule():
    assert np.linalg.norm(R.LIGHT3) == pytest.approx(1.0)
    assert R.LIGHT3[2] > 0 and R.LIGHT == pytest.approx(R.LIGHT3[:2])


def test_auto_view_ties_go_to_the_direction_far_from_the_axes():
    # a planar square of atoms is overlap-free from every direction: the tie goes to the view
    # whose viewing direction has the smallest largest component
    pc = np.array([[2, 2, 0], [-2, 2, 0], [-2, -2, 0], [2, -2, 0]], float)
    view = R.auto_view(pc, np.full(4, 0.2), np.zeros((4, 4), bool))
    n = view[2]
    assert np.abs(n).max() < 0.85


def test_spoke_labels_move_along_the_spoke_to_avoid_a_ball():
    pc = np.zeros((1, 3))
    sc = R.Scene(pc, np.array([0.2]), ['k'], np.zeros((1, 1), bool), np.eye(3))
    ends, cand = R.principal_spokes(sc, pc, np.array([0.2]))
    k = 72 * 0.5
    pos, boxes = R.spoke_labels(sc, ends, cand, k, 8.0, (-3, 3), (-3, 3))
    assert pos.shape == (3, 2) and len(boxes) == 3
    for a in range(3):
        assert any(np.allclose(pos[a], c) for c in cand[a])
    # a ball sitting on the nearest candidate of spoke a pushes its label to a later one
    ball = cand[0][0]
    pc2 = np.array([[0, 0, 0], [ball[0], ball[1], 0.0]])
    sc2 = R.Scene(pc2, np.array([0.2, 0.2]), ['k', 'k'], np.zeros((2, 2), bool), np.eye(3))
    pos2, _ = R.spoke_labels(sc2, ends, cand, k, 8.0, (-6, 6), (-6, 6))
    assert not np.allclose(pos2[0], cand[0][0]) and any(np.allclose(pos2[0], c) for c in cand[0])


def test_atom_labels_avoid_spoke_label_boxes_and_stay_in_the_axes():
    res, pc, radii, colors, bonds = arrays(ACET)
    sc = R.Scene(pc, radii, colors, bonds, R.oblique_view(-30, 25))
    k = 72 * 0.3
    lo, hi = R.spoke_extent(sc, pc, radii, R.PAD + R.LABEL_PAD)
    ends, cand = R.principal_spokes(sc, pc, radii)
    pos, boxes = R.spoke_labels(sc, ends, cand, k, 8.0, (lo[0], hi[0]), (lo[1], hi[1]))
    texts = [R.atom_label(a, i) for i, a in enumerate(res.atoms)]
    plans = R.place_labels(sc, R.label_groups(sc, texts), k, 6.0, (lo[0], hi[0]), (lo[1], hi[1]), (), None, boxes)
    xy = sc.s[:, :2] * k
    for p in plans:
        ctr = xy[p.lead] + np.array(p.offset)
        w, h = R.text_width(p.text, 6.0), 6.0 * 1.05
        assert np.all(ctr - [w / 2, h / 2] >= np.array([lo[0], lo[1]]) * k - 1e-6)
        assert np.all(ctr + [w / 2, h / 2] <= np.array([hi[0], hi[1]]) * k + 1e-6)
        for bc, bw, bh in boxes:
            ox = min(ctr[0] + w / 2, bc[0] + bw / 2) - max(ctr[0] - w / 2, bc[0] - bw / 2)
            oy = min(ctr[1] + h / 2, bc[1] + bh / 2) - max(ctr[1] - h / 2, bc[1] - bh / 2)
            assert not (ox > 1 and oy > 1)


def test_forced_labels_are_dropped_above_the_cost_ceiling():
    plans = [[R.LabelPlan(0, (0,), 'a', (0, 0), 0.5), R.LabelPlan(1, (1,), 'b', (0, 0), R.FORCE_LABEL_COST + 1)]]
    assert R.select_labels(plans, 2) == [{0}]
    plans = [[R.LabelPlan(0, (0,), 'a', (0, 0), 0.5), R.LabelPlan(1, (1,), 'b', (0, 0), R.LABEL_DROP_COST + 1)]]
    assert R.select_labels(plans, 2) == [{0, 1}]


def test_tick_bins_and_widen():
    assert R.tick_bins(3.0, 7.0) > R.tick_bins(1.0, 7.0) >= 2
    (x0, x1), (y0, y1) = R.widen((-1, 3), (0, 2), 1.0)
    assert (x0, x1, y0, y1) == (-5, 7, -2, 4)


def test_legend_layout_wraps_to_the_available_width():
    one = [['Rotor axis', 'rho']]
    assert R.legend_layout(one, 7.0, 400)[:2] == (2, 1)
    wide = [['Rotor axis, angle (axis, a) = 12.3', 'rho, angle (rho, a) = 45.6']]
    ncol, rows, order, w = R.legend_layout(wide, 7.0, 150)
    assert (ncol, rows) == (1, 2) and order == [0, 1]
    two = [['Rotor 1 axis', 'rho1'], ['Rotor 2 axis', 'rho2']]
    assert R.legend_layout(two, 7.0, 400)[:3] == (2, 2, [0, 1, 2, 3])
    ncol, rows, order, _ = R.legend_layout(two, 7.0, 130)
    assert (ncol, rows, order) == (2, 2, [0, 2, 1, 3])        # one row per rotor
    assert R.legend_layout(two, 7.0, 20)[:2] == (1, 4)


def test_row_layout_flatness_threshold_is_in_the_documented_range():
    assert 0 < R.ROW_MIN_ASPECT < 0.5
