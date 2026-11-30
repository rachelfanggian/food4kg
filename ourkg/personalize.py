"""Personalized food recommendation: methods A (gap × E) and C (health constraints).

    python3 ourkg/personalize.py                 # 5 virtual profiles, every E source
    PERSONALIZE_E=knhanes python3 ourkg/personalize.py

Plan: `PERSONALIZE.md` §4–§7. This is the **virtual-profile gate** of §7: if the
five profiles do not get different lists here, real KNHANES data is not used yet.

How a food is scored for one person
-----------------------------------
Personal data stays in **nutrient/compound space** (§1). For each nutrient with a
2025 KDRI value (`setup/kdris.csv`):

  gap[n]    = clip((target - intake) / target, 0, 1)      how much is missing
  excess[m] = clip((intake - upper) / upper, 0, 1)        how far over a limit
  cover[f,n] = min(amount per serving / target, 1)        one serving's share

  score(f) = Σ_n cover[f,n] · gap[n] · w[n]  -  Σ_m min(amount[f,m] / upper[m], 1) · excess[m]

`w[n]` comes from an E source (`E_SOURCES`). **Equal weights are always run as a
control** (PERSONALIZE.md §10: KNHANES E is all positive, so it may add nothing).

Amounts are **per serving**, not per 100 g (§3 (2)): FDC food_portion median,
filled with the food-group median (`analyze.serving_grams`). Capping `cover` at 1
stops one fortified food from dominating.

Method C removes foods that break a person's health limits before ranking (§4-C).
Limits use KDRI values and our own per-serving shares (`SERVING_SHARE`), not KG
inference (§18).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import outp, depression_e                      # noqa: E402
import knhanes                                             # noqa: E402

TOP_K = 10
CURATED = ('foundation_food', 'sr_legacy_food', 'survey_fndds_food')
# FDC amounts are in grams (build.py UNIT_MODE). KDRI units per gram:
UNIT_PER_G = {'mg': 1e3, 'mg_NE': 1e3, 'ug': 1e6, 'ug_DFE': 1e6, 'g': 1.0}
SUGARS = ('C00089', 'C00031', 'C00095')        # sucrose, glucose, fructose
# Method C: one serving may use at most this share of a daily limit.
SERVING_SHARE = 0.25
E_SOURCES = ('equal', 'knhanes', 'nhanes', 'promenda')
# A portion larger than this is a package or a whole animal ("1 turkey"), not one
# serving. The first run put whole turkeys and pork shoulders on top because the
# FDC median included such portions.
MAX_PORTION_G = 500
# Foods that are not eaten in this form. `toperr.POWDER` covers powders and
# supplements; the first run also surfaced dry raw legumes (eaten cooked),
# defatted meals, fortified "formulated bars" and frozen concentrates.
NOT_AS_EATEN = (r'mature seeds, raw|meal, defatted|formulated bar|'
                r'dry, not reconstituted|frozen concentrate|, dry\b|dehydrated')


def serving_grams(foods):
    """Median portion per food from FDC food_portion, ignoring portions over
    `MAX_PORTION_G`. Missing values get the food-group median, then the overall median."""
    from common import CACHE
    d = os.path.join(CACHE, 'fdc_portion')
    files = [os.path.join(d, f) for f in ('survey.csv', 'sr_legacy.csv')
             if os.path.exists(os.path.join(d, f))]
    if not files:
        sys.exit('ourkg/cache/fdc_portion/ is empty. Extract food_portion.csv from the '
                 'FDC survey and full zips (DATA.md §1).')
    fp = pd.concat([pd.read_csv(f, dtype=str) for f in files])
    fp['g'] = pd.to_numeric(fp.gram_weight, errors='coerce')
    med = fp[(fp.g > 0) & (fp.g <= MAX_PORTION_G)].groupby('fdc_id').g.median()
    s = foods.fdc_id.astype(str).map(med)
    s = s.fillna(s.groupby(foods.food_group).transform('median'))
    return s.fillna(s.median())


# ---------------------------------------------------------------- foods
def food_table():
    """Curated foods × nutrients per serving, in KDRI units. Also returns grams."""
    import toperr
    long = pd.read_csv(outp('food_compound_long.csv'))
    foods = pd.read_csv(outp('foods.csv')).set_index('food_key')
    foods = foods[foods.data_type.isin(CURATED) & (foods.food_group != 'Baby Foods')]
    name = foods.food_name.astype(str)
    foods = foods[~name.str.contains(toperr.POWDER, case=False, regex=True)
                  & ~name.str.contains(NOT_AS_EATEN, case=False, regex=True)]
    kd = knhanes.kdris().dropna(subset=['kegg']).drop_duplicates('kegg')
    unit = dict(zip(kd.kegg, kd.unit))
    unit['C00187'] = 'mg'                                   # cholesterol limit is mg/day
    keep = list(unit) + list(SUGARS)
    F = (long[long.food_key.isin(foods.index) & long.kegg.isin(keep)]
         .pivot_table(index='food_key', columns='kegg', values='amount_g', fill_value=0.0)
         .reindex(index=foods.index, columns=keep).fillna(0.0))
    grams = serving_grams(foods).values
    per_serving = F.mul(grams / 100.0, axis=0)
    for k, u in unit.items():
        per_serving[k] *= UNIT_PER_G[u]
    per_serving['sugars_g'] = per_serving[list(SUGARS)].sum(axis=1)
    return foods.assign(serving_g=grams), per_serving.drop(columns=list(SUGARS))


# ---------------------------------------------------------------- people
def egfr(creatinine, age, female):
    """CKD-EPI 2021 (race-free) eGFR, mL/min/1.73m²."""
    k, a = (0.7, -0.241) if female else (0.9, -0.302)
    r = creatinine / k
    return 142 * min(r, 1) ** a * max(r, 1) ** -1.2 * 0.9938 ** age * (1.012 if female else 1)


def conditions(row):
    """Health flags from KNHANES exam values. Missing values give no flag."""
    def gt(v, t):
        return pd.notna(v) and v >= t
    flags = set()
    if gt(row.get('HE_sbp'), 140) or gt(row.get('HE_dbp'), 90):
        flags.add('hypertension')
    if gt(row.get('HE_glu'), 126) or gt(row.get('HE_HbA1c'), 6.5):
        flags.add('diabetes')
    if gt(row.get('HE_chol'), 240) or gt(row.get('HE_TG'), 200):
        flags.add('dyslipidemia')
    cr = row.get('HE_crea')
    if pd.notna(cr) and cr > 0 and egfr(cr, row['age'], row['sex'] == 2) < 60:
        flags.add('ckd')
    return flags


def virtual_profiles(year=2024):
    """Five §7 profiles built from KNHANES medians of the matching sex/age group.

    Only intakes are changed by a factor; flags are set directly. These are test
    cases for the method, not real people.
    """
    d = knhanes.load(year)
    d = d[(d.age >= 19) & (d.N_EN > 0)]
    nut = [v for v in knhanes.kdris().knhanes_var.unique()] + ['N_CHOL']
    spec = [
        ('healthy_young_man', 1, 25, {}, set()),
        ('hypertensive_middle_man', 1, 52, {'N_NA': 1.6, 'N_K': 0.7}, {'hypertension'}),
        ('diabetic_depressed_older_woman', 2, 70, {'*': 0.8, 'N_FOLATE': 0.6, 'N_VITC': 0.6},
         {'diabetes'}),
        ('underweight_young_woman', 2, 22, {'*': 0.6}, set()),
        ('ckd_older_man', 1, 68, {}, {'ckd'}),
    ]
    out = []
    for name, sex, age, mult, flags in spec:
        lo, hi = (age // 10) * 10 - 5, (age // 10) * 10 + 5
        g = d[(d.sex == sex) & d.age.between(lo, hi)]
        intake = g[nut].median()
        for v in nut:
            intake[v] *= mult.get(v, mult.get('*', 1.0))
        out.append({'profile': name, 'sex': sex, 'age': age, 'flags': flags,
                    'intake': intake, 'n_ref': len(g)})
    return out


# ---------------------------------------------------------------- scoring
def e_weights(source, kegg_codes):
    """Weight per compound from an E source. Missing compounds get 0."""
    if source == 'equal':
        return pd.Series(1.0, index=kegg_codes)
    if source == 'knhanes':
        e = pd.read_csv(outp('compound_depression_knhanes.csv')).set_index('kegg').e_knhanes
    elif source == 'nhanes':
        e = pd.read_csv(outp('compound_depression_nhanes.csv')).set_index('kegg').e_nhanes
    elif source == 'promenda':
        e = depression_e('e_shrunk')
    else:
        sys.exit(f'unknown E source: {source}')
    return e.reindex(kegg_codes).fillna(0.0)


def person_needs(intake, sex, age):
    """gap per target nutrient and excess per limited nutrient, both keyed by KEGG."""
    kd = knhanes.kdris()
    req = knhanes.requirement(kd, sex, age)
    kegg = kd.dropna(subset=['kegg']).drop_duplicates('knhanes_var').set_index('knhanes_var').kegg
    gap, excess, target, upper = {}, {}, {}, {}
    for var, k in kegg.items():
        t, u, x = req.loc[var, 'target'], req.loc[var, 'upper'], intake.get(var, np.nan)
        if pd.isna(x):
            continue
        if var == 'N_NA':                       # sodium: only the limit matters
            upper[k] = u
            excess[k] = float(np.clip((x - u) / u, 0, 1))
            continue
        target[k] = t
        gap[k] = float(np.clip((t - x) / t, 0, 1))
    lim = pd.read_csv(knhanes.KDRIS.replace('kdris.csv', 'kdris_limits.csv'))
    chol = lim[lim.nutrient == 'cholesterol'].value.iloc[0]
    if pd.notna(intake.get('N_CHOL')):
        upper['C00187'] = chol
        excess['C00187'] = float(np.clip((intake['N_CHOL'] - chol) / chol, 0, 1))
    return (pd.Series(gap), pd.Series(excess), pd.Series(target), pd.Series(upper))


def allowed(per_serving, flags, target, upper):
    """Method C: True for foods that keep every flagged limit (hard filter).

    Safety wins over benefit: a CKD potassium limit applies even though the
    hypertension rule would reward potassium (PERSONALIZE.md §4-C).
    """
    ok = pd.Series(True, index=per_serving.index)
    s = SERVING_SHARE
    if 'hypertension' in flags:
        ok &= per_serving['C01330'] <= s * 2300                 # sodium CDRR
    if 'ckd' in flags:
        ok &= per_serving['C00238'] <= s * target.get('C00238', 3500)
        ok &= per_serving['C06262'] <= s * target.get('C06262', 650)
    if 'diabetes' in flags:
        ok &= per_serving['sugars_g'] <= s * 50                 # 10% of 2,000 kcal as sugar
    if 'dyslipidemia' in flags:
        ok &= per_serving['C00187'] <= s * upper.get('C00187', 300)
    return ok


def score(per_serving, gap, excess, target, upper, w):
    """Method A score per food (see module docstring)."""
    s = pd.Series(0.0, index=per_serving.index)
    for k, g in gap.items():
        if g > 0 and w.get(k, 0) != 0:
            s += (per_serving[k] / target[k]).clip(upper=1) * g * w[k]
    for k, x in excess.items():
        if x > 0:
            s -= (per_serving[k] / upper[k]).clip(upper=1) * x
    return s


def gap_after(per_serving, top, intake_kegg, target):
    """Number of target nutrients still below target after eating the top 3 foods."""
    add = per_serving.loc[top[:3], list(target.index)].sum()
    before = int((intake_kegg[target.index] < target).sum())
    after = int(((intake_kegg[target.index] + add) < target).sum())
    return before, after


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


# ---------------------------------------------------------------- run
def run(sources=E_SOURCES):
    import toperr
    foods, per_serving = food_table()
    print(f'[1/3] foods {len(foods):,} (curated, no baby food) × nutrients {per_serving.shape[1]}')
    profiles = virtual_profiles()
    kegg_of = knhanes.kdris().dropna(subset=['kegg']).drop_duplicates('knhanes_var')
    kegg_of = dict(zip(kegg_of.knhanes_var, kegg_of.kegg)) | {'N_CHOL': 'C00187'}
    rows, tops = [], {}
    for src in sources:
        w = e_weights(src, per_serving.columns)
        for p in profiles:
            gap, excess, target, upper = person_needs(p['intake'], p['sex'], p['age'])
            ok = allowed(per_serving, p['flags'], target, upper)
            sc = score(per_serving[ok], gap, excess, target, upper, w)
            top = list(sc.sort_values(ascending=False).index[:TOP_K])
            tops[(src, p['profile'])] = top
            intake_kegg = pd.Series({kegg_of[v]: x for v, x in p['intake'].items() if v in kegg_of})
            before, after = gap_after(per_serving, top, intake_kegg, target)
            res = foods.loc[top, ['fdc_id', 'food_name', 'food_group']].reset_index()
            _, err = toperr.flag(res, K=TOP_K)
            viol = int((~allowed(per_serving.loc[top], p['flags'], target, upper)).sum())
            rows.append({'e_source': src, 'profile': p['profile'], 'flags': ','.join(sorted(p['flags'])),
                         'candidates': int(ok.sum()), 'below_target_before': before,
                         'below_target_after_top3': after, 'constraint_violations': viol,
                         'sanity_errors': err['total_dedup'], 'small_serving': err['small_serving'],
                         'powder': err['powder'], 'syrup': err['syrup'], 'extras': err['extras'],
                         'top10': ' | '.join(foods.loc[top, 'food_name'].str[:40])})
    t = pd.DataFrame(rows)
    names = [p['profile'] for p in profiles]
    t['jaccard_median'] = [float(np.median([jaccard(tops[(r.e_source, r.profile)], tops[(r.e_source, o)])
                                            for o in names if o != r.profile])) for r in t.itertuples()]
    t.to_csv(outp('personalize_profiles.csv'), index=False)
    print('[2/3] per profile and E source')
    print(t.drop(columns=['top10']).to_string(index=False))
    print('[3/3] same profile, different E source — Top-10 overlap with equal weights')
    for src in sources[1:]:
        ov = [len(set(tops[(src, n)]) & set(tops[('equal', n)])) for n in names]
        print(f'    {src:9s} {ov} (out of {TOP_K})')
    return t, tops


if __name__ == '__main__':
    src = os.environ.get('PERSONALIZE_E')
    run((src,) if src else E_SOURCES)
