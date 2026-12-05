# -*- coding: utf-8 -*-
"""Blend files of the ILI analysis (old_flusight/blend_3way_honest.csv and old_flusight/v_*/blend_3way_honest.csv), read
with the overcorrection safeguard of the paper: each branch's correction divided by the scale is limited to [-1, 1]
before the branches are combined with the stored blend weights (the weights were selected on the unclipped branches).
The ILI scale is 1, so the limit is one percentage point of wILI.

The archived files store the branch corrections as produced and the blend of the unclipped branches. Files written by
31b_old_blend_honest.py or _ili_blend_cv.py with STS_CLIP=1 (the default) store the blend of the clipped branches;
both kinds are read correctly, because the blend is rebuilt here from the branch columns and the weights."""
import pandas as pd

BRANCHES = ['hybrid_correction', 'lstm_correction', 'gat_correction']
WEIGHTS = ['w_hybrid', 'w_lstm', 'w_gat']


def _blend(b, suffix=''):
    return sum(b[w] * b[c + suffix] for w, c in zip(WEIGHTS, BRANCHES))


def safeguard(b):
    """Blend table with the branch columns limited to +-scale and the blend rebuilt from them. The unclipped branch
    corrections and their blend are kept in the columns *_raw."""
    b = b.copy()
    s = b['scale']
    for c in BRANCHES:
        b[c + '_raw'] = b[c]
        b[c] = b[c].clip(lower=-s, upper=s)
    b['blend_correction_raw'] = _blend(b, '_raw')
    b['blend_correction'] = _blend(b)
    if 'ensemble_value' in b.columns and 'target_value' in b.columns:
        b['corrected'] = (b['ensemble_value'] + b['blend_correction']).clip(lower=0)
        b['corrected_error'] = b['corrected'] - b['target_value']
    return b


def load_ili_blend(path):
    return safeguard(pd.read_csv(path))
