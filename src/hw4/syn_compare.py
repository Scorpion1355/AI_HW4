"""Aggregate paired comparison of ov_eval runs on one partition (incumbent / control / treatment). Counts only."""
import argparse, collections, json
from pathlib import Path
from .answers import canonical
from .data import load_train
from .matrix import read_split
from .paired import load_result, write_json


def system(run, ids, gold):
    run = Path(run); cb = json.loads((run / 'correct_by_id_private.json').read_text(encoding='utf-8')); met = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    c = collections.Counter(); per = {}
    for i in ids:
        t = load_result(run, 'tool', i); r = load_result(run, 'reasoning', i); ok = t['status'] == 'ok'; tc = ok and t['answer'] == gold[i]
        kind = 'tool_correct' if tc else 'tool_valid_wrong' if ok else 'tool_fail:' + t.get('failure', '?') + (':' + t['execution_error'] if t.get('execution_error') else '')
        if not ok:
            kind += '|fallback_' + ('correct' if r is not None and r['status'] == 'ok' and r['answer'] == gold[i] else 'wrong' if r is not None and r['status'] == 'ok' else 'invalid')
        c[kind.split('|')[0] if False else kind] += 1; per[i] = {'kind': kind, 'pipeline': cb[i]['pipeline']}
    return {'correct': sum(v['pipeline'] for v in per.values()), 'tool_correct': sum(cb[i]['tool'] for i in ids), 'kinds': dict(c), 'process_seconds': met['process_seconds'], 'counts': {k: met['counts'].get(k) for k in ('tool_executed', 'tool_valid_but_wrong', 'fallback_rows', 'fallback_correct', 'fallback_invalid', 'tool_generation_seconds', 'fallback_generation_seconds', 'pipeline_end_to_end_seconds')}}, per


def pair(a, b, ids):
    return {'b_wins': sum(b[i]['pipeline'] and not a[i]['pipeline'] for i in ids), 'a_wins': sum(a[i]['pipeline'] and not b[i]['pipeline'] for i in ids), 'both_correct': sum(a[i]['pipeline'] and b[i]['pipeline'] for i in ids), 'both_wrong': sum(not a[i]['pipeline'] and not b[i]['pipeline'] for i in ids)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--partition', choices=['inner_dev', 'validation'], required=True)
    ap.add_argument('--incumbent', required=True); ap.add_argument('--control', required=True); ap.add_argument('--treatment', required=True); ap.add_argument('--output', required=True); a = ap.parse_args()
    m = read_split(a.manifest); ids = m['splits'][a.partition]; rows = {r['id']: r for r in load_train('data/train.csv') if r['id'] in set(ids)}; gold = {i: canonical(rows[i]['answer']) for i in ids}
    S = {}; P = {}
    for name, run in (('incumbent', a.incumbent), ('control', a.control), ('treatment', a.treatment)): S[name], P[name] = system(run, ids, gold)
    out = {'partition': a.partition, 'n': len(ids), 'systems': S,
           'control_vs_incumbent': pair(P['incumbent'], P['control'], ids), 'treatment_vs_incumbent': pair(P['incumbent'], P['treatment'], ids), 'treatment_vs_control': pair(P['control'], P['treatment'], ids)}
    skills = collections.defaultdict(lambda: collections.Counter())
    for i in ids:
        for name in S: skills[rows[i]['skill_title']][name] += int(P[name][i]['pipeline']); skills[rows[i]['skill_title']]['n'] += int(name == 'incumbent')
    out['by_skill'] = {k: dict(v) for k, v in sorted(skills.items())}
    write_json(Path(a.output), out)
    for name in S: print(name, S[name]['correct'], '/', len(ids), S[name]['kinds'])
    for k in ('control_vs_incumbent', 'treatment_vs_incumbent', 'treatment_vs_control'): print(k, out[k], '(a=first-named baseline side; b_wins = second wins)')


if __name__ == '__main__': main()
