"""Golden regression cases.

EXAMPLES mirror run_examples.sh and compare against the committed outputs in
examples/. LITERATURE cases live in tests/golden/<dir>/; regenerate them
with `python tests/golden/regen.py` only for an intended change in the numbers.

Each case: (directory, xyz file, CLI args, output stem).
Plots are always suppressed (-s). Only the CSV and JSON files are golden (compared
within tolerance by key); printed text and PNGs are not.
"""

EXAMPLES = [
    ('acetaldehyde', 'acetaldehyde.xyz', ['-r', '1,4,5,6'], 'acetaldehyde'),
    ('acetaldehyde-subs', 'acetaldehyde.xyz', ['-r', '1,4,5,6', '-a', 'C,H,O', '-bf', 'outputs'], 'acetaldehyde'),
    ('cl-succinimide', 'cl-succinimide.xyz', [], 'cl-succinimide'),
    ('ocs', 'ocs.xyz', ['-t', '1e-8'], 'ocs'),
    ('ocs', 'ocs.xyz', [], 'ocs'),
] + [
    ('ac-ala-ome', 'ac-ala-ome.xyz', ['-r', r, '-o', f'ac-ala-ome-{t}-moments.csv'], f'ac-ala-ome-{t}')
    for r, t in [('0,1,2,3', 'r0123'), ('13,14,15,16', 'r13141516'), ('17,18,19,20', 'r17181920')]
]

LITERATURE = [
    # 2-atom rotor (com-frame via auto), Larsen 1979 r_s structure
    ('phenol', 'phenol_rs_larsen1979.xyz', ['-r', '6,12'], 'phenol-oh'),
    ('phenol', 'phenol_rs_larsen1979.xyz', ['-r', '6,12', '-i', '12-2'], 'phenol-od'),
    ('phenol', 'phenol_rs_larsen1979.xyz', ['-r', '6,12', '-ra', 'bond'], 'phenol-oh-bond'),
    # two equivalent tops, Se connectivity, Pandey & Dreizler 1977 r_s
    ('dmse', 'dmse_rs.xyz', ['-r', '1,2,3,4'], 'dmse-top1'),
    ('dmse', 'dmse_rs.xyz', ['-r', '5,6,7,8'], 'dmse-top2'),
    # both dmse tops in one run: coupled F matrix, exact equal to the XIAM model on principal axes
    ('dmse', 'dmse_rs.xyz', ['-r', '1,2,3,4', '-r', '5,6,7,8'], 'dmse-two-rotors'),
    # methyl acetate, Tudorie et al. J. Mol. Spectrosc. 269, 211 (2011), doi:10.1016/j.jms.2011.07.005;
    # MP2/6-311++G(d,p) SI Table S1. Tops: acetyl CH3 (3-6), ester O-CH3 (7-10); bond axes reproduce
    # the paper's geometry-derived f12
    ('methyl-acetate', 'ma_mp2_6311ppgdp.xyz', ['-r', '3,4,5,6', '-r', '7,8,9,10'], 'methyl-acetate-two-rotors'),
    ('methyl-acetate', 'ma_mp2_6311ppgdp.xyz', ['-r', '3,4,5,6', '-r', '7,8,9,10', '-ra', 'bond'],
     'methyl-acetate-two-rotors-bond'),
    # 3,5-dimethylanisole, Khemissi et al. Molecules 30, 1195 (2025), doi:10.3390/molecules30061195;
    # B3LYP-D3BJ/6-311++G(d,p) SI Table S1. Ring methyls (C7, C8) and the OMe methyl (C10)
    ('35dma', '35dma_b3lypd3bj_6311ppgdp.xyz', ['-r', '6,10,11,12', '-r', '7,13,14,15'], '35dma-ring-methyls'),
    ('35dma', '35dma_b3lypd3bj_6311ppgdp.xyz',
     ['-r', '6,10,11,12', '-r', '7,13,14,15', '-r', '9,16,17,18'], '35dma-three-rotors'),
    # nonplanar lambda_c, Baweja 2023 MP2 structure
    ('4mnp', '4mnp1_mp2.xyz', ['-r', '8,13,14,15'], '4mnp-mp2'),
    # BELGI TAPE5 example (Ac-Ala-OMe), non-default axis definitions
    ('tape5', 'tape5.xyz', ['-r', '0,1,2,3', '-ra', 'centroid'], 'tape5-centroid'),
    ('tape5', 'tape5.xyz', ['-r', '0,1,2,3', '-ra', 'normal'], 'tape5-normal'),
    ('tape5', 'tape5.xyz', ['-r', '0,1,2,3', '-ra', 'com-frame', '-a', 'C'], 'tape5-com-frame-subs'),
]


def literature_args(xyz, args, stem):
    """CLI args for a literature case, writing {stem}-moments.csv / {stem}-all.csv (each with a .json sibling)."""
    batch = any(a in args for a in ('-t', '-a', '-m', '-e', '-c'))
    out = ['-bo', f'{stem}-all.csv'] if batch else ['-o', f'{stem}-moments.csv']
    return [xyz, *args, '-s', *out]
