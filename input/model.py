"""
PLS-SEM model definition for hasil-polda data, expressed natively in Python
(importable) instead of the old `model.txt` mini-DSL.

This module exposes a single ``MODEL`` dict with the same shape that
``plscl.parse_model()`` used to produce from the text file:

    MODEL = {
        'labels':           {LV_code: display_name, ...},
        'indicator_labels': {indicator_code: display_name, ...},
        'outer':            {LV_code: [indicator_code, ...], ...},
        'inner':            [(hypothesis_id, from_LV, to_LV), ...],
        'indirect':         [(hypothesis_id, [LV1, LV2, LV3]), ...],
    }

`plscl.py` turns this into the `plspm` library's own `Structure` / `Config`
objects at runtime (see `_make_structure` / `build_configs`), following the
pattern shown in the plspm guide (https://pypi.org/project/plspm/):

    structure = Structure()
    structure.add_path(['X1'], ['Y1', 'Z1', 'Z2'])
    ...
    config = Config(structure.path(), scaled=False)
    config.add_lv_with_columns_named('X1', Mode.A, df, 'AvX1')
"""

# Latent variable display names
labels = {
    'X1': 'Kepemimpinan',
    'X2': 'Budaya Organisasi',
    'Z1': 'Motivasi Kerja',
    'Z2': 'Komitmen Organisasi',
    'Y1': 'Kinerja Personil',
}

# Indicator (manifest variable group) display names
indicator_labels = {
    'X11': 'Kesadaran Diri',
    'X12': 'Kesadaran Sosial',
    'X13': 'Pengelolaan Diri',
    'X21': 'Budaya Kelompok',
    'X22': 'Budaya Adhokrasi',
    'X23': 'Budaya Rasional',
    'X24': 'Budaya Hirarki',
    'Z11': 'Pencapaian',
    'Z12': 'Pengakuan',
    'Z13': 'Tanggung Jawab',
    'Z14': 'Pengembangan',
    'Z21': 'Komitmen Afektif',
    'Z22': 'Komitmen Berkelanjutan',
    'Z23': 'Komitmen Normatif',
    'Y11': 'Perilaku Kerja',
    'Y12': 'Penghargaan',
    'Y13': 'Hukuman',
    'Y14': 'Kontrak Kerja',
    'Y15': 'Tugas Tambahan',
}

# Outer (measurement) model: LV -> its indicator groups
outer = {
    'X1': ['X11', 'X12', 'X13'],
    'X2': ['X21', 'X22', 'X23', 'X24'],
    'Z1': ['Z11', 'Z12', 'Z13', 'Z14'],
    'Z2': ['Z21', 'Z22', 'Z23'],
    'Y1': ['Y11', 'Y12', 'Y13', 'Y14', 'Y15'],
}

# Inner (structural) model: direct hypotheses, (hypothesis_id, from_LV, to_LV)
inner = [
    ('H1', 'X1', 'Y1'),
    ('H2', 'X1', 'Z1'),
    ('H3', 'X1', 'Z2'),
    ('H4', 'X2', 'Y1'),
    ('H5', 'X2', 'Z2'),
    ('H6', 'X2', 'Z1'),
    ('H7', 'Z1', 'Y1'),
    ('H8', 'Z2', 'Y1'),
]

# Indirect / mediation hypotheses, (hypothesis_id, [LV1, LV2, LV3])
indirect = [
    ('H9',  ['X1', 'Z1', 'Y1']),
    ('H10', ['X1', 'Z2', 'Y1']),
    ('H11', ['X2', 'Z2', 'Y1']),
    ('H12', ['X2', 'Z1', 'Y1']),
]

MODEL = {
    'labels': labels,
    'indicator_labels': indicator_labels,
    'outer': outer,
    'inner': inner,
    'indirect': indirect,
}
