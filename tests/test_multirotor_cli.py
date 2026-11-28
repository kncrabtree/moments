"""Command line, printed report and plots with several rotors."""
import re
import subprocess
import sys

import pytest

from conftest import ROOT
from rotmoments import compute, from_json, moments_calc, read_csv, to_record

DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
TOPS = [[1, 2, 3, 4], [5, 6, 7, 8]]
TWO = ['-r', '1,2,3,4', '-r', '5,6,7,8']
CM1 = 29979.2458


@pytest.fixture
def dmse(tmp_path):
    p = tmp_path / 'dmse_rs.xyz'
    p.write_text(DMSE.read_text())
    return p


def run(cwd, *args, check=True):
    return subprocess.run([sys.executable, str(ROOT / 'moments.py'), *args], cwd=cwd, check=check,
                          capture_output=True, text=True)


def test_repeatable_r_and_ra(dmse, tmp_path):
    p = run(tmp_path, dmse.name, *TWO, '-ra', 'principal', '-ra', 'bond', '-s', '-d')
    assert 'Rotor 1: atoms' in p.stdout and 'Rotor 2: atoms' in p.stdout
    assert p.stdout.index('Rotor axis definition: principal') < p.stdout.index('Rotor 2: atoms') < p.stdout.index('Rotor axis definition: bond')
    run(tmp_path, dmse.name, *TWO, '-ra', 'bond', '-s', '-q', '-o', 'one.csv')
    rec = read_csv(tmp_path / 'one.csv')
    assert [r['axis_definition'] for r in rec.metadata['rotors']] == ['bond', 'bond']
    run(tmp_path, dmse.name, *TWO, '-s', '-q', '-o', 'auto.csv')
    rec = read_csv(tmp_path / 'auto.csv')
    assert [r['axis_definition_requested'] for r in rec.metadata['rotors']] == ['auto', 'auto']
    run(tmp_path, dmse.name, *TWO, '-ra', 'principal', '-ra', 'bond', '-s', '-q', '-o', 'mixed.csv')
    rec = read_csv(tmp_path / 'mixed.csv')
    assert [r['axis_definition'] for r in rec.metadata['rotors']] == ['principal', 'bond']


@pytest.mark.parametrize('ras,nr', [(['principal', 'bond', 'bond'], 2), (['bond', 'bond'], 1),
                                    (['bond', 'bond', 'bond'], 2)])
def test_wrong_ra_count_is_an_error(dmse, tmp_path, ras, nr):
    args = [dmse.name, *TWO[:2 * nr]]
    for ra in ras:
        args += ['-ra', ra]
    p = run(tmp_path, *args, '-s', '-d', check=False)
    assert p.returncode == 2
    assert f'-ra was given {len(ras)} times' in p.stderr
    assert not list(tmp_path.glob('*.csv'))


def test_single_rotor_report_is_not_numbered(dmse, tmp_path):
    single = run(tmp_path, dmse.name, '-r', '1,2,3,4', '-s', '-d').stdout
    assert 'Rotor: atoms C1 H2 H3 H4 (frame atom Se0)' in single
    assert 'Rotor 1' not in single and 'Torsional coupling' not in single
    auto = run(tmp_path, dmse.name, '-r', '1,2,3,4', '-ra', 'auto', '-s', '-d').stdout
    #the report differs only in the Command line of the header
    drop = lambda text: [l for l in text.splitlines() if not l.startswith('Command:')]
    assert drop(auto) == drop(single) and auto != single


def numbers(text):
    return [float(x) for x in re.findall(r'-?\d+\.\d+', text)]


def test_two_rotor_report_matches_coupling(dmse, tmp_path):
    res = compute(str(dmse), rotor_atoms=TOPS)
    out = run(tmp_path, dmse.name, *TWO, '-s', '-d').stdout
    assert out.count('Rotor 1: atoms') == 1 and out.count('Rotor 2: atoms') == 1
    assert out.index('Rotor 1:') < out.index('Rotor 2:') < out.index('Torsional coupling')
    # BJ, BK and B- are molecular: printed once per representation row
    assert out.count('BJ   ') == 4
    sec = out[out.index('Torsional coupling'):]
    blocks = {m.group(1): m.group(2) for m in re.finditer(
        r'  ([^\n]*(?:matrix) \([^\n]*\))\n((?:    .*\n){2})', sec)}
    c = res.coupling
    expected = {'I_red matrix (amu A^2)': (c.i_red, 1e-6),
                'F matrix (MHz)': (c.F, 1e-4),
                'F matrix (cm-1)': (c.F / CM1, 1e-9),
                'XIAM-model F matrix (MHz)': (c.F_xiam_model, 1e-4),
                'XIAM-model F matrix (cm-1)': (c.F_xiam_model / CM1, 1e-9)}
    for label, (m, tol) in expected.items():
        assert numbers(blocks[label]) == pytest.approx(list(m.ravel()), abs=tol), label
    for rot in res.rotors:
        assert f'{rot.F:.4f} MHz' in out
    assert f'{abs(c.F_xiam_model - c.F).max():.4f} MHz' in sec


def test_report_through_moments_calc(dmse, capsys):
    moments_calc(str(dmse), rotor_atoms=TOPS, noplots=True, nooutfile=True)
    out = capsys.readouterr().out
    assert 'Rotor 2: atoms' in out and 'Torsional coupling (2 tops' in out


def test_two_rotor_csv_and_json_round_trip(dmse, tmp_path):
    run(tmp_path, dmse.name, *TWO, '-s', '-q', '-o', 'two.csv')
    ref = to_record(compute(str(dmse), rotor_atoms=TOPS))
    from_csv = read_csv(tmp_path / 'two.csv')
    from_js = from_json(tmp_path / 'two.json')
    assert from_csv == from_js
    assert from_js.metadata['rotors'] == ref.metadata['rotors']
    assert from_js.values.keys() == ref.values.keys()
    assert from_js.values['coupling.F.1.2'] == pytest.approx(ref.values['coupling.F.1.2'], rel=1e-12)
    assert from_js.values['rotor2.F0'] == pytest.approx(ref.values['rotor2.F0'], rel=1e-12)


def test_two_rotor_batch(dmse, tmp_path):
    p = run(tmp_path, dmse.name, *TWO, '-a', 'C', '-bf', 'out', '-bo', 'all.csv', '-s')
    assert '3:  C5-13' in p.stdout
    for key in ('rotor1.F0', 'rotor2.F0', 'coupling.F.1.2', 'coupling.F_xiam_model.2.2'):
        assert re.search(rf'^{re.escape(key)} +\S', p.stdout, re.M), key
    table, _ = read_csv(tmp_path / 'all.csv')
    assert table.shape[1] >= 4 and 'coupling.F.1.2' in table.index
    recs = from_json(tmp_path / 'all.json')
    assert len(recs) == 3 and len(recs[0].metadata['rotors']) == 2
    # the two 13C isotopologues are the same molecule with the tops swapped
    assert recs[1].values['coupling.F.1.2'] == pytest.approx(recs[2].values['coupling.F.1.2'], rel=1e-9)
    assert recs[1].values['rotor1.F0'] == pytest.approx(recs[2].values['rotor2.F0'], rel=1e-12)
    for n in (1, 2, 3):
        assert (tmp_path / 'out' / f'dmse_rs{n}.csv').exists()
        assert from_json(tmp_path / 'out' / f'dmse_rs{n}.json').values['coupling.F.1.1']


@pytest.mark.parametrize('plot3d', [False, True])
def test_two_rotor_plots(dmse, tmp_path, plot3d):
    _, figs, axes = moments_calc(str(dmse), rotor_atoms=TOPS, quiet=True, nooutfile=True, plot3d=plot3d,
                                 plotfile=str(tmp_path / 'p'))
    assert len(axes) == 3
    assert len(figs) == (3 if plot3d else 1)
    labels = ['Rotor 1 axis', '$\\rho_1$', 'Rotor 2 axis', '$\\rho_2$']
    legend = figs[0].legends[0]
    assert [t.get_text() for t in legend.get_texts()] == labels
    for ax in axes:
        colors = {ln.get_gid(): ln.get_color() for ln in ax.get_lines() if ln.get_gid()}
        assert colors['rotor1.axis'] != colors['rotor2.axis']
        assert colors['rotor1.axis'] == colors['rotor1.rho']
    names = ('ab', 'ac', 'bc') if plot3d else ('planes',)
    for s in names:
        assert (tmp_path / f'p-{s}.png').stat().st_size > 0
