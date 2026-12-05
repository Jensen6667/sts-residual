# -*- coding: utf-8 -*-
"""Re-apply the manuscript's [-1, 1] safeguard to a blend file and score it.

The submitted v1 results (correction/_canonical_2026-07/blend_3way_results_honest.csv) satisfy exactly
    blend_correction = w_hybrid * clip(hybrid) + w_lstm * clip(lstm) + w_gat * clip(gat),   clip(c) = min(max(c, -scale), scale)
i.e. each component's relative correction is clipped to [-1, 1] before blending (verified 2026-10-26: max |diff| = 0),
while 23b_blend_honest.py as it stands blends the raw components. This script recomputes blend_correction /
corrected / corrected_error with the clip (weights unchanged) and writes <file>_clip.csv next to the input.
usage: python _reblend_clip.py file1.csv [file2.csv ...]   (also prints the scores via _score_blend.report)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _score_blend import report  # noqa: E402


def reblend(path):
    b = pd.read_csv(path, dtype={'location': str})
    s = b['scale']
    clip = lambda c: b[c].clip(lower=-s, upper=s)  # noqa: E731
    b['blend_correction'] = b['w_hybrid'] * clip('hybrid_correction') + b['w_lstm'] * clip('lstm_correction') + b['w_gat'] * clip('gat_correction')
    b['corrected'] = (b['ensemble_mean'] + b['blend_correction']).clip(lower=0)
    b['corrected_error'] = b['corrected'] - b['target_value']
    out = path[:-4] + '_clip.csv'
    b.to_csv(out, index=False)
    binds = (b[['hybrid_correction', 'lstm_correction', 'gat_correction']].abs().gt(s, axis=0)).mean()
    print(f"[reblend] {path} -> {out}; clip binds on hybrid/lstm/gat: {binds['hybrid_correction']:.1%}/{binds['lstm_correction']:.1%}/{binds['gat_correction']:.1%} of rows")
    return out


if __name__ == '__main__':
    print('WIS improvement % vs FluSight-ensemble, h0 / h1 / h2 / h3 (safeguard re-applied)')
    for p in sys.argv[1:]:
        report(reblend(p))
