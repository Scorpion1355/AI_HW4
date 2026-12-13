"""Deterministic synthetic-problem *content* generators (no natural-language problem text).

Each family samples mathematical parameters from a seeded RNG, computes the exact label two independent ways
(primary closed form / alternate brute force or inverse check), builds the target expression string for the
expression executor, and emits an English *specification* of the mathematical content that a local open model
turns into a Ukrainian problem. No fit/inner/validation/test record is read here.
"""
import hashlib, math, random, re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP, getcontext
from fractions import Fraction

getcontext().prec = 60
VERSION = 'syn-families-v1.2'

# Mechanism groups chosen from fit-only failure diagnosis (see runs/syn_v1/diagnosis_summary.json).
MECHANISMS = {
    'rounding_place_value': ['round_place', 'round_estimate'],
    'divisibility_counting': ['count_range', 'count_list', 'extreme_multiple'],
    'exact_quotient_representation': ['mixed_to_improper', 'share_fraction', 'decimal_scale', 'exact_decimal_quotient'],
    'arithmetic_mean': ['mean_list', 'missing_from_mean'],
}
FAMILY_MECH = {f: m for m, fs in MECHANISMS.items() for f in fs}
ASKED_KEYS = ['rounded_value', 'estimate_result', 'count_multiples_in_range', 'count_listed_divisible', 'extreme_multiple', 'improper_fraction',
              'fraction_share', 'scaled_decimal', 'decimal_quotient', 'arithmetic_mean', 'missing_value', 'other']
PLACES = {10: 'tens', 100: 'hundreds', 1000: 'thousands', 10000: 'ten_thousands', 100000: 'hundred_thousands'}
THEMES = ['a school', 'a farm', 'a shop', 'a library', 'a sports club', 'a train journey', 'a kitchen', 'a garden', 'a building site', 'a museum', 'a toy factory',
          'a bus station', 'a post office', 'a fruit market', 'a science club', 'a workshop', 'a zoo', 'a bakery', 'a river trip', 'a village fair']


def rng_for(family, index, salt='syn-v1'):
    return random.Random(int(hashlib.sha256(f'{salt}|{family}|{index}'.encode()).hexdigest()[:16], 16))


def fmt(x):
    """Canonical text of an int / Decimal / Fraction-free decimal for statements and expressions."""
    if isinstance(x, int): return str(x)
    d = Decimal(x).normalize(); s = format(d, 'f')
    return s


def canon_fraction(fr):
    fr = Fraction(fr)
    return str(fr.numerator) if fr.denominator == 1 else f'{fr.numerator}/{fr.denominator}'


def canon_decimal(fr):
    """Terminating decimal canonical text (matches hw4.answers.canonical conventions) or raise."""
    fr = Fraction(fr); d = fr.denominator
    for p in (2, 5):
        while d % p == 0: d //= p
    if d != 1: raise ValueError('nonterminating')
    dec = Decimal(fr.numerator) / Decimal(fr.denominator)
    s = format(dec.normalize(), 'f')
    if '.' in s: s = s.rstrip('0').rstrip('.')
    return s or '0'


def numbers_in(text):
    """Counter of canonical numeric tokens appearing in free text (digits only)."""
    out = Counter()
    for tok in re.findall(r'\d+(?:[   ]\d{3})*(?:[.,]\d+)?', text):
        t = re.sub(r'[   ]', '', tok).replace(',', '.')
        out[format(Decimal(t).normalize(), 'f')] += 1
    return out


def _spec(**kw): return kw


# ---------------------------------------------------------------- families
def f_round_place(r):
    k = r.randint(3, 7); lo = 10 ** (k - 1); j = r.randint(1, min(k - 1, 5)); P = 10 ** j
    rule = r.choices(['nearest', 'down', 'up'], [70, 15, 15])[0]
    n = r.randint(lo, 10 ** k - 1)
    if rule == 'nearest' and r.random() < .2: n = (n // P) * P + P // 2  # exercise exact ties
    if rule != 'nearest' and n % P == 0: n += r.randint(1, P - 1)
    n = max(n, P)
    if rule == 'nearest': expr = f'round({n} / {P}, 0, half_up) * {P}'; ans = ((n + P // 2) // P) * P
    elif rule == 'down': expr = f'{n} // {P} * {P}'; ans = (n // P) * P
    else: expr = f'({n} + {P - 1}) // {P} * {P}'; ans = -((-n) // P) * P
    # alternate: Decimal/brute-force over neighbouring multiples
    cand = [m for m in range((n // P) * P - P, (n // P) * P + 2 * P + 1, P) if m >= 0]
    if rule == 'nearest': alt = min(sorted(cand, reverse=True), key=lambda m: (abs(m - n), -m))  # ties -> larger
    elif rule == 'down': alt = max(m for m in cand if m <= n)
    else: alt = min(m for m in cand if m >= n)
    place = PLACES[P]; unit = place.replace('_', ' '); desc = {'nearest': f'to the nearest {unit[:-1]} (the ordinary school rounding rule)', 'down': f'down to {unit} (the largest multiple of {P} not exceeding it)', 'up': f'up to {unit} (the smallest multiple of {P} not less than it)'}[rule]
    return dict(params={'n': n, 'place': P, 'rule': rule, 'digits': k}, representation='integer', expression=expr, answer=str(ans), alt_answer=str(alt), given=[fmt(n)],
                asked='rounded_value', attrs={'rule': rule, 'place': place},
                spec=f'Round the natural number {n} {desc}. The problem must ask for the rounded natural number. Name the rounding place ({place.replace("_", " ")}) explicitly in the problem{"" if rule == "nearest" else " and say clearly that it is rounded " + rule}.')


def f_round_estimate(r):
    P = r.choice([10, 100, 1000]); a = r.randint(3 * P, 60 * P) + r.randint(0, P - 1); b = r.randint(2 * P, 40 * P) + r.randint(0, P - 1)
    op = r.choice(['sum', 'difference'])
    if op == 'difference' and a < b: a, b = b, a
    ra = ((a + P // 2) // P) * P; rb = ((b + P // 2) // P) * P
    if op == 'difference' and ra == rb: a += P; ra = ((a + P // 2) // P) * P
    sym = '+' if op == 'sum' else '-'
    expr = f'round({a} / {P}, 0, half_up) * {P} {sym} round({b} / {P}, 0, half_up) * {P}'
    ans = ra + rb if op == 'sum' else ra - rb
    da = Decimal(a) / Decimal(P); db = Decimal(b) / Decimal(P)
    alt = int(da.quantize(Decimal(1), ROUND_HALF_UP)) * P + (1 if op == 'sum' else -1) * int(db.quantize(Decimal(1), ROUND_HALF_UP)) * P
    place = PLACES[P]
    return dict(params={'a': a, 'b': b, 'place': P, 'op': op}, representation='integer', expression=expr, answer=str(ans), alt_answer=str(alt), given=[fmt(a), fmt(b)],
                asked='estimate_result', attrs={'op': op, 'place': place},
                spec=f'Estimate the {op} of the natural numbers {a} and {b}: first round each number to the nearest {place.replace("_", " ")[:-1]} (the ordinary school rounding rule), then {"add" if op == "sum" else "subtract the second from the first"} the rounded numbers. The problem must ask for this estimated result.')


def f_count_range(r):
    d = r.randint(2, 12); a = r.randint(1, 150); b = a + r.randint(30, 400)
    ans = b // d - (a - 1) // d; alt = sum(1 for x in range(a, b + 1) if x % d == 0)
    return dict(params={'a': a, 'b': b, 'd': d}, representation='integer', expression=f'{b} // {d} - {a - 1} // {d}', answer=str(ans), alt_answer=str(alt), given=[fmt(a), fmt(b), fmt(d)],
                asked='count_multiples_in_range', attrs={},
                spec=f'Count how many natural numbers from {a} to {b} inclusive are divisible by {d} (divisible without remainder). The problem must ask for this count.')


def f_count_list(r):
    d = r.choice([2, 3, 4, 5, 6, 9, 10]); k = r.randint(5, 7)
    for _ in range(50):
        nums = [r.randint(12, 999) for _ in range(k)]
        if len(set(nums)) == k and 1 <= sum(x % d == 0 for x in nums) <= k - 1: break
    cnt = sum(1 for x in nums if x % d == 0)
    expr = ' + '.join(f'(1 - min(1, {x} % {d}))' for x in nums)
    alt = len([x for x in nums if (x // d) * d == x])
    return dict(params={'nums': nums, 'd': d}, representation='integer', expression=expr, answer=str(cnt), alt_answer=str(alt), given=[fmt(x) for x in nums] + [fmt(d)],
                asked='count_listed_divisible', attrs={},
                spec=f'Among the natural numbers {", ".join(map(str, nums))}, count how many are divisible by {d} (without remainder). The problem must list exactly these numbers and ask for the count.')


def f_extreme_multiple(r):
    n = r.choice([2, 3, 4]); d = r.randint(3, 19); kind = r.choice(['smallest', 'largest'])
    lo, hi = 10 ** (n - 1), 10 ** n - 1
    if kind == 'smallest': ans = (lo + d - 1) // d * d; expr = f'({lo} + {d - 1}) // {d} * {d}'; alt = next(x for x in range(lo, hi + d + 1) if x % d == 0)
    else: ans = hi // d * d; expr = f'{hi} // {d} * {d}'; alt = next(x for x in range(hi, 0, -1) if x % d == 0)
    return dict(params={'digits': n, 'd': d, 'kind': kind}, representation='integer', expression=expr, answer=str(ans), alt_answer=str(alt), given=[fmt(d), fmt(n)],
                asked='extreme_multiple', attrs={'kind': kind, 'digits': str(n)},
                spec=f'Find the {kind} {n}-digit natural number that is divisible by {d}. The problem must state the number of digits ({n}) and ask for the {kind} such number.')


def f_mixed_to_improper(r):
    d = r.randint(2, 12); n = r.randint(1, d - 1)
    while math.gcd(n, d) != 1: n = r.randint(1, d - 1)
    w = r.randint(1, 12); ans = Fraction(w * d + n, d); alt = Fraction(w) + Fraction(n, d)
    return dict(params={'w': w, 'n': n, 'd': d}, representation='fraction', expression=f'({w} * {d} + {n}) / {d}', answer=canon_fraction(ans), alt_answer=canon_fraction(alt), given=[fmt(w), fmt(n), fmt(d)],
                asked='improper_fraction', attrs={},
                spec=f'Convert the mixed number with whole part {w} and fractional part {n}/{d} into an improper fraction. The problem must give the whole part {w} and the fraction {n}/{d} and its final question must explicitly ask for the answer as an improper fraction.')


def f_share_fraction(r):
    b = r.randint(2, 12); parts = r.randint(1, 3)
    for _ in range(50):
        xs = [r.randint(1, 30) for _ in range(parts)]
        if sum(xs) % b != 0 and math.gcd(sum(xs), b) < b: break
    t = sum(xs); ans = Fraction(t, b)
    expr = f'({" + ".join(map(str, xs))}) / {b}' if parts > 1 else f'{xs[0]} / {b}'
    alt = Fraction(sum(Fraction(x) for x in xs)) / b
    return dict(params={'xs': xs, 'b': b}, representation='fraction', expression=expr, answer=canon_fraction(ans), alt_answer=canon_fraction(alt), given=[fmt(x) for x in xs] + [fmt(b)],
                asked='fraction_share', attrs={},
                spec=f'The quantities {", ".join(map(str, xs))} (in the same units, combined if more than one) are shared equally among {b} recipients. The problem must ask for each recipient\'s share, and its final question must explicitly say that the answer is to be written as an ordinary (common) fraction, not as a decimal or a mixed number.')


def f_decimal_scale(r):
    places = r.randint(1, 3); whole = r.choice([0, r.randint(1, 99), r.randint(1, 999)])
    frac = r.randint(1, 10 ** places - 1); x = Decimal(whole) + Decimal(frac) / Decimal(10 ** places)
    k = r.choice([10, 100, 1000]); op = r.choice(['multiply', 'divide'])
    xs = fmt(x); xf = Fraction(xs)
    ans = xf * k if op == 'multiply' else xf / k
    alt = Decimal(xs).scaleb(len(str(k)) - 1 if op == 'multiply' else -(len(str(k)) - 1))
    alts = format(alt.normalize(), 'f')
    return dict(params={'x': xs, 'k': k, 'op': op}, representation='decimal', expression=f'{xs} * {k}' if op == 'multiply' else f'{xs} / {k}', answer=canon_decimal(ans), alt_answer=canon_decimal(Fraction(alts)),
                given=[xs, fmt(k)], asked='scaled_decimal', attrs={'op': op},
                spec=f'{"Multiply" if op == "multiply" else "Divide"} the decimal number {xs} {"by" if op == "divide" else "by"} {k}. The problem must ask for the resulting decimal number.')


def f_exact_decimal_quotient(r):
    b = r.choice([2, 4, 5, 8, 16, 20, 25, 40]); a = r.randint(3, 400)
    while a % b == 0: a = r.randint(3, 400)
    ans = Fraction(a, b)
    alt = Decimal(a) / Decimal(b)
    return dict(params={'a': a, 'b': b}, representation='decimal', expression=f'{a} / {b}', answer=canon_decimal(ans), alt_answer=canon_decimal(Fraction(format(alt.normalize(), 'f'))), given=[fmt(a), fmt(b)],
                asked='decimal_quotient', attrs={},
                spec=f'Divide {a} by {b} exactly. The problem must ask for the exact quotient, and its final question must explicitly say that the answer is to be written as a decimal number (the quotient is not a whole number).')


def f_mean_list(r):
    k = r.randint(3, 6)
    if r.random() < .75:
        while True:
            m = r.randint(8, 200); nums = [r.randint(max(1, m - 15), m + 15) for _ in range(k - 1)]; nums.append(m * k - sum(nums))
            if nums[-1] >= 1: break
    else:
        k = r.choice([2, 4, 5]); nums = [r.randint(5, 150) for _ in range(k)]
    tot = sum(nums); ans = Fraction(tot, k)
    rep = 'integer' if ans.denominator == 1 else 'decimal'
    alt = Fraction(sum(Fraction(x) for x in nums), 1) / k
    ans_s = canon_fraction(ans) if rep == 'integer' else canon_decimal(ans)
    alt_s = canon_fraction(alt) if rep == 'integer' else canon_decimal(alt)
    return dict(params={'nums': nums}, representation=rep, expression=f'({" + ".join(map(str, nums))}) / {k}', answer=ans_s, alt_answer=alt_s, given=[fmt(x) for x in nums],
                asked='arithmetic_mean', attrs={},
                spec=f'Find the arithmetic mean (average) of the {k} numbers {", ".join(map(str, nums))}. The problem must give exactly these numbers and ask for their arithmetic mean.')


def f_missing_from_mean(r):
    k = r.randint(3, 6); m = r.randint(8, 150); nums = [r.randint(max(1, m - 12), m + 12) for _ in range(k - 1)]
    miss = m * k - sum(nums)
    while miss < 1:
        nums = [r.randint(max(1, m - 12), m + 12) for _ in range(k - 1)]; miss = m * k - sum(nums)
    # inverse check: mean of completed list equals m
    assert Fraction(sum(nums) + miss, k) == m
    alt = [x for x in range(1, m * k + 1) if Fraction(sum(nums) + x, k) == m]
    return dict(params={'nums': nums, 'k': k, 'm': m}, representation='integer', expression=f'{m} * {k} - ({" + ".join(map(str, nums))})', answer=str(miss), alt_answer=str(alt[0]) if len(alt) == 1 else 'AMBIGUOUS',
                given=[fmt(x) for x in nums] + [fmt(k), fmt(m)], asked='missing_value', attrs={},
                spec=f'There are {k} numbers in total. Their arithmetic mean is {m}. The {k - 1} known numbers are {", ".join(map(str, nums))}. Find the missing {k}-th number. The problem must state the total count {k}, the mean {m}, and all known numbers.')


FAMILIES = {'round_place': f_round_place, 'round_estimate': f_round_estimate, 'count_range': f_count_range, 'count_list': f_count_list, 'extreme_multiple': f_extreme_multiple,
            'mixed_to_improper': f_mixed_to_improper, 'share_fraction': f_share_fraction, 'decimal_scale': f_decimal_scale, 'exact_decimal_quotient': f_exact_decimal_quotient,
            'mean_list': f_mean_list, 'missing_from_mean': f_missing_from_mean}
MECH_WEIGHTS = {'rounding_place_value': 30, 'divisibility_counting': 30, 'exact_quotient_representation': 22, 'arithmetic_mean': 18}
MECH_QUOTA = {'rounding_place_value': 77, 'divisibility_counting': 77, 'exact_quotient_representation': 56, 'arithmetic_mean': 46}


def schedule(index, enabled=None, salt='syn-v1'):
    """Deterministic mechanism/family assignment for candidate `index`."""
    r = random.Random(int(hashlib.sha256(f'{salt}|sched|{index}'.encode()).hexdigest()[:16], 16))
    mechs = [m for m in MECH_WEIGHTS if not enabled or any(f in enabled for f in MECHANISMS[m])]
    m = r.choices(mechs, [MECH_WEIGHTS[x] for x in mechs])[0]
    fams = [f for f in MECHANISMS[m] if not enabled or f in enabled]
    return m, r.choice(fams)


def make_candidate(index, enabled=None, salt='syn-v1'):
    mech, fam = schedule(index, enabled, salt)
    r = rng_for(fam, index, salt)
    c = FAMILIES[fam](r)
    seed = int(hashlib.sha256(f'{salt}|{fam}|{index}'.encode()).hexdigest()[:16], 16)
    theme = THEMES[random.Random(seed ^ 0x5bd1e995).randrange(len(THEMES))]
    if r.random() < .15: theme = 'no story at all (a short direct mathematical task)'
    c.update(index=index, family=fam, mechanism=mech, generator_version=VERSION, seed=seed, theme=theme, salt=salt)
    return c


def param_key(c):
    return c['family'] + '|' + repr(sorted(c['params'].items(), key=lambda kv: kv[0]))
