# -*- coding: utf-8 -*-
"""Batch 3, item B (+ R2#16, R4#3): do large and small jurisdictions behave differently?
Final run (nine-team target, GAT_1L, 5 seeds, safeguard), corrections applied to the FluSight-ensemble quantiles.
Size classes: terciles of the 52 sub-national locations by population (18 small / 17 medium / 17 large).
Outputs: report/batch3/state_size_table.csv, state_size_by_location.csv, figures B1-B3 in report/figs_batch3/.
usage: python _b3_state_size.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _common_b3 as C

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
ABBR = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '15': 'HI',
        '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN',
        '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
        '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA',
        '54': 'WV', '55': 'WI', '56': 'WY', '72': 'PR', 'US': 'US'}
pop = pd.Series(C.STATE_POP).drop('US')
order = pop.sort_values().index.tolist()
CLS = {l: ('small' if i < 18 else 'medium' if i < 35 else 'large') for i, l in enumerate(order)}
print('small :', ' '.join(ABBR[l] for l in order[:18]), f"(pop <= {pop[order[17]] / 1e6:.1f} M)")
print('medium:', ' '.join(ABBR[l] for l in order[18:35]), f"(<= {pop[order[34]] / 1e6:.1f} M)")
print('large :', ' '.join(ABBR[l] for l in order[35:]))
ens = C.build_ens()
METHODS = [('blend_correction', 'STS blend'), ('hybrid_correction', 'Seasonal alone'), ('lstm_correction', 'LSTM alone'), ('gat_correction', 'GAT alone'), ('tt', 'fixed two-term')]
rng = np.random.default_rng(20261111)


def block_ci(m, mask, B=1000, L=4):
    """Moving-block bootstrap (circular, 4-week blocks within season) CI of the improvement, on weekly sums."""
    d = m[mask]
    out = []
    w = d.groupby(['season', 'reference_date'])[['wis_o', 'wis_c']].sum().reset_index()
    seas = [g[['wis_o', 'wis_c']].values for _, g in w.groupby('season')]
    for _ in range(B):
        so = sc = 0.0
        for a in seas:
            n = len(a)
            starts = rng.integers(0, n, size=int(np.ceil(n / L)))
            idx = ((starts[:, None] + np.arange(L)) % n).ravel()[:n]
            so += a[idx, 0].sum()
            sc += a[idx, 1].sum()
        out.append((1 - sc / so) * 100)
    return np.percentile(out, [2.5, 97.5])


rows, loc_rows = [], []
SC = {}
for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    sm, frames = C.seed_mean(files)
    tt = C.two_term(ens, mode)
    r = sm.merge(tt[C.KEY + ['tt']], on=C.KEY, how='left')
    r = r[r['location'] != 'US'].copy()
    r['cls'] = r['location'].map(CLS)
    print(f"\n===== {mode}: WIS improvement % vs FluSight-ensemble by population class, h0 / h1 / h2 / h3 [95% block-bootstrap CI for the blend and two-term] =====")
    for col, label in METHODS:
        if col == 'tt':
            ms = [C.apply_and_score(r, 'tt')]
        else:  # mean over the five seed replicates of the per-seed improvement (the paper's convention)
            ms = []
            for fr in frames:
                f2 = fr[fr['location'] != 'US'].copy()
                ms.append(C.apply_and_score(f2, col))
        for m in ms:
            m['cls'] = m['location'].map(CLS)
        SC[(mode, col)] = ms
        for cls in ['small', 'medium', 'large', 'all 52']:
            vals = np.mean([[C.imp(m, (m['horizon'] == h) & ((m['cls'] == cls) if cls != 'all 52' else True)) for h in range(4)] for m in ms], axis=0)
            mae = np.mean([[C.imp(m, (m['horizon'] == h) & ((m['cls'] == cls) if cls != 'all 52' else True), 'ae_o', 'ae_c') for h in range(4)] for m in ms], axis=0)
            line = f"  {label:15s} {cls:7s} WIS {C.fmt(vals)} | MAE {C.fmt(mae)}"
            cis = [(np.nan, np.nan)] * 4
            if col in ('blend_correction', 'tt'):
                m0 = ms[0]
                cis = [block_ci(m0, (m0['horizon'] == h) & ((m0['cls'] == cls) if cls != 'all 52' else True)) for h in range(4)]
                line += ' | CI ' + ' '.join(f"[{a:.0f},{b:.0f}]" for a, b in cis)
            print(line)
            for h in range(4):
                rows.append({'mode': mode, 'method': label, 'class': cls, 'horizon': h, 'wis_imp': vals[h], 'mae_imp': mae[h], 'ci_lo': cis[h][0], 'ci_hi': cis[h][1]})
    # unweighted mean of per-location improvements (R2#17: pooled vs unweighted) for the blend
    m0 = SC[(mode, 'blend_correction')]
    for h in range(4):
        per = np.mean([m[m['horizon'] == h].groupby('location').apply(lambda x: (1 - x['wis_c'].sum() / x['wis_o'].sum()) * 100) for m in m0], axis=0)
        idx = m0[0][m0[0]['horizon'] == h].groupby('location').size().index
        per = pd.Series(per, index=idx)
        pertt = SC[(mode, 'tt')][0]
        pertt = pertt[pertt['horizon'] == h].groupby('location').apply(lambda x: (1 - x['wis_c'].sum() / x['wis_o'].sum()) * 100)
        for l in idx:
            loc_rows.append({'mode': mode, 'horizon': h, 'location': l, 'abbr': ABBR[l], 'pop': pop[l], 'class': CLS[l], 'blend_imp': per[l], 'tt_imp': pertt[l]})
    lr = pd.DataFrame([x for x in loc_rows if x['mode'] == mode])
    print('  blend, per-location improvements: ' + ' | '.join(
        f"h{h}: pooled {C.imp(m0[0], m0[0]['horizon'] == h):.1f}, unweighted mean {lr[lr['horizon'] == h]['blend_imp'].mean():.1f}, median {lr[lr['horizon'] == h]['blend_imp'].median():.1f}, "
        f"improved in {(lr[lr['horizon'] == h]['blend_imp'] > 0).sum()}/52" for h in range(4)))

# ------------------------------------------------------------------ how much of a location's needed correction is the shared (cross-location) component?
r, _ = C.seed_mean(C.LOSO_FILES)
r = r[r['location'] != 'US'].copy()
r['need'] = -r['rel_error']
r['inc'] = r['target_value'] / r['scale']
snr = []
for h in range(4):
    d = r[r['horizon'] == h]
    W = d.pivot_table(index='reference_date', columns='location', values='need')
    for l in W.columns:
        others = W.drop(columns=l).mean(axis=1)
        ok = W[l].notna() & others.notna()
        cc = np.corrcoef(W.loc[ok, l], others[ok])[0, 1]
        # lag-1 autocorrelation of the needed correction within season (persistence = something learnable)
        x = d[d['location'] == l].sort_values('reference_date')
        ac = np.mean([np.corrcoef(g['need'].values[1:], g['need'].values[:-1])[0, 1] for _, g in x.groupby('season') if len(g) > 5])
        snr.append({'horizon': h, 'location': l, 'corr_with_other_locations': cc, 'lag1_autocorr': ac, 'mean_incidence': d[d['location'] == l]['inc'].mean(),
                    'mean_count': d[d['location'] == l]['target_value'].mean()})
snr = pd.DataFrame(snr)
loc = pd.DataFrame(loc_rows).merge(snr, on=['horizon', 'location'], how='left')
loc.to_csv(os.path.join(C.OUT, 'state_size_by_location.csv'), index=False)
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'state_size_table.csv'), index=False)
print("\n===== structure of the needed correction by class (LOSO rows): corr with the mean of the other locations / lag-1 autocorrelation / mean weekly count =====")
snr['class'] = snr['location'].map(CLS)
for cls in ['small', 'medium', 'large']:
    s = snr[snr['class'] == cls]
    print(f"  {cls:7s} shared-component corr {C.fmt([s[s['horizon'] == h]['corr_with_other_locations'].mean() for h in range(4)])} | lag-1 autocorr "
          f"{C.fmt([s[s['horizon'] == h]['lag1_autocorr'].mean() for h in range(4)])} | mean weekly admissions {s['mean_count'].mean():.0f}")
ll = loc[loc['mode'] == 'loso']
print("  corr(per-location blend improvement, log population): " + C.fmt([np.corrcoef(np.log10(ll[ll['horizon'] == h]['pop']), ll[ll['horizon'] == h]['blend_imp'])[0, 1] for h in range(4)]))
print("  corr(per-location blend improvement, mean incidence): " + C.fmt([np.corrcoef(ll[ll['horizon'] == h]['mean_incidence'], ll[ll['horizon'] == h]['blend_imp'])[0, 1] for h in range(4)]))
print("  corr(per-location blend improvement, shared-component corr): " + C.fmt([np.corrcoef(ll[ll['horizon'] == h]['corr_with_other_locations'], ll[ll['horizon'] == h]['blend_imp'])[0, 1] for h in range(4)]))
for tag in ['AK', 'HI', 'PR', 'CA', 'WA']:
    x = ll[ll['abbr'] == tag].sort_values('horizon')
    print(f"  {tag}: blend {C.fmt(x['blend_imp'].values)} | two-term {C.fmt(x['tt_imp'].values)} | shared corr {C.fmt(x['corr_with_other_locations'].values)} | incidence {x['mean_incidence'].iloc[0]:.2f}/100k")

# ------------------------------------------------------------------ figures
for xcol, xlab, name, logx in [('pop', 'population', 'B1_improvement_vs_population.png', True), ('mean_incidence', 'mean weekly admissions per 100k', 'B2_improvement_vs_incidence.png', False)]:
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey='row')
    for a, mode in enumerate(['loso', 'forward']):
        for h in range(4):
            ax = axes[a, h]
            d = loc[(loc['mode'] == mode) & (loc['horizon'] == h)]
            ax.axhline(0, color='#bbbbbb', lw=0.7)
            ax.scatter(d[xcol], d['blend_imp'], s=14, color='#d95f02', alpha=0.8, label='STS blend')
            ax.scatter(d[xcol], d['tt_imp'], s=14, color='#7570b3', alpha=0.5, marker='s', label='fixed two-term')
            for _, x in d.iterrows():
                if x['abbr'] in ('AK', 'HI', 'PR', 'CA', 'WA', 'TX', 'NY', 'FL', 'WY', 'VT') or abs(x['blend_imp']) > 20:
                    ax.annotate(x['abbr'], (x[xcol], x['blend_imp']), fontsize=7, xytext=(2, 2), textcoords='offset points')
            if logx:
                ax.set_xscale('log')
            rho = np.corrcoef(np.log10(d[xcol]) if logx else d[xcol], d['blend_imp'])[0, 1]
            ax.set_title(f"{mode}, h{h} (r = {rho:.2f})")
            if a == 1:
                ax.set_xlabel(xlab)
            if h == 0:
                ax.set_ylabel('WIS improvement over FluSight-ensemble (%)')
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, name), dpi=140)
    plt.close(fig)

t = pd.DataFrame(rows)
fig, axes = plt.subplots(2, 4, figsize=(14, 5.8), sharey=True)
for a, mode in enumerate(['loso', 'forward']):
    for h in range(4):
        ax = axes[a, h]
        for k, (lab, colr) in enumerate([('STS blend', '#d95f02'), ('fixed two-term', '#7570b3'), ('Seasonal alone', '#1f77b4'), ('LSTM alone', '#e6ab02'), ('GAT alone', '#1b9e77')]):
            d = t[(t['mode'] == mode) & (t['horizon'] == h) & (t['method'] == lab)].set_index('class').reindex(['small', 'medium', 'large'])
            x = np.arange(3) + (k - 2) * 0.16
            ax.bar(x, d['wis_imp'], width=0.15, color=colr, label=lab)
            if lab in ('STS blend', 'fixed two-term'):
                ax.errorbar(x, d['wis_imp'], yerr=[d['wis_imp'] - d['ci_lo'], d['ci_hi'] - d['wis_imp']], fmt='none', ecolor='#333333', lw=0.8)
        ax.axhline(0, color='#888888', lw=0.7)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(['small', 'medium', 'large'])
        ax.set_title(f"{mode}, h{h}")
        if h == 0:
            ax.set_ylabel('WIS improvement (%)')
axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
fig.suptitle('WIS improvement over the FluSight-ensemble by population tercile (bars: 95% block-bootstrap interval)', y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'B3_by_size_class.png'), dpi=140)
plt.close(fig)
print('\nfigures in', C.FIG)
