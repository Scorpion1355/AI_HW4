"""CPU assembly of the verified synthetic pool: dedup, contamination guard, quotas, review sample. Aggregates printed only."""
import argparse, hashlib, json, random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from . import syn_families as sf
from .data import load_train
from .matrix import MODELS, read_split
from .paired import write_json
from .syn_generate import norm_text

MAX_TRACE_TOKENS = 150


def load_candidates(dirs):
    cands = []; infos = []
    for d in dirs:
        for f in sorted(Path(d).glob('chunk_*.json')):
            x = json.loads(f.read_text(encoding='utf-8')); infos.append(x['info'])
            for c in x['candidates']: c['pool_dir'] = str(d); cands.append(c)
    return cands, infos


def similar(a, b, thr=.9):
    s = SequenceMatcher(None, a, b, autojunk=False)
    return s.real_quick_ratio() >= thr and s.quick_ratio() >= thr and s.ratio() >= thr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pool-dirs', nargs='+', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--output', required=True); ap.add_argument('--target', type=int, default=256); ap.add_argument('--exclude-families', nargs='*', default=[]); a = ap.parse_args()
    from transformers import AutoTokenizer
    modelid, revision = MODELS['gemma']; gtok = AutoTokenizer.from_pretrained(modelid, revision=revision, local_files_only=True)
    m = read_split(a.manifest); part = {i: p for p, ids in m['splits'].items() for i in ids}
    real = [(r['id'], norm_text(r['statement'])) for r in load_train('data/train.csv')]
    cands, infos = load_candidates(a.pool_dirs)
    stage = defaultdict(Counter); drop = Counter(); accepted = []; seen_keys = set(); seen_text = set(); by_family_text = defaultdict(list); quota = Counter(); overlap_hits = Counter()
    for c in sorted(cands, key=lambda c: (c['pool_dir'], c['index'])):
        f = c['family']; s = stage[f]; s['candidates'] += 1
        if f in a.exclude_families: continue
        ch = c['checks']
        s['content_ok'] += int(all(ch.get(k) for k in ('content_alt_equal', 'content_executor_equal', 'content_canonical')))
        s['wording_deterministic'] += int(bool(ch.get('wording_deterministic'))); s['semantic'] += int(bool(ch.get('semantic_ok')))
        s['blind_tool'] += int(bool(ch.get('blind_tool_equals_label'))); s['blind_reason'] += int(bool(ch.get('blind_reason_equals_label'))); s['verified'] += int(c['verified'])
        for r in ch.get('wording_reasons', []): s['reject_' + r] += 1
        if not c['verified']: continue
        key = sf.param_key(c); t = norm_text(c['wording'])
        if key in seen_keys: drop['duplicate_parameters'] += 1; continue
        if t in seen_text: drop['duplicate_wording'] += 1; continue
        if any(similar(t, o) for o in by_family_text[f]): drop['near_duplicate_wording'] += 1; continue
        hit = next((i for i, r in real if similar(t, r)), None)
        if hit is not None: overlap_hits[part.get(hit, 'unlisted')] += 1; drop['similar_to_real_statement'] += 1; continue
        trace = c['blind_reason']['text'].strip().splitlines()
        trace = '\n'.join(x.rstrip() for x in trace[:-1] if x.strip()) + ('\n' if len(trace) > 1 else '') + 'Відповідь: ' + c['answer']
        ntok = len(gtok.encode(trace, add_special_tokens=False)) + 1
        if ntok > MAX_TRACE_TOKENS: drop['trace_too_long'] += 1; continue
        mech = c['mechanism']
        if quota[mech] >= sf.MECH_QUOTA[mech]: drop['mechanism_quota_full'] += 1; continue
        seen_keys.add(key); seen_text.add(t); by_family_text[f].append(t); quota[mech] += 1; s['accepted'] += 1
        accepted.append({'synthetic_id': None, 'family': f, 'mechanism': mech, 'generator_version': c['generator_version'], 'candidate_index': c['index'], 'pool_dir': c['pool_dir'], 'seed': c['seed'], 'salt': c['salt'],
                         'params': c['params'], 'intended_quantity': c['asked'], 'intended_attrs': c['attrs'], 'representation': c['representation'], 'statement': c['wording'], 'answer': c['answer'], 'expression': c['expression'],
                         'reasoning_target': trace, 'reasoning_target_gemma_tokens': ntok, 'given_numbers': c['given'], 'spec_en': c['spec'], 'theme': c['theme'], 'checks': ch, 'blind_tool_payload': c['blind_tool']['payload'],
                         'semantic_raw': c.get('semantic_raw')})
        if len(accepted) >= a.target: break
    accepted.sort(key=lambda r: hashlib.sha256(('order' + r['family'] + str(r['candidate_index']) + r['pool_dir']).encode()).hexdigest())
    for n, r in enumerate(accepted): r['synthetic_id'] = f'syn-{n:04d}'
    rev = infos[0]['model_revision'] if infos else None
    total_wall = sum(i['wall_seconds'] for i in infos); total_cand = sum(i['n'] for i in infos)
    summary = {'accepted': len(accepted), 'target': a.target, 'by_mechanism': dict(quota), 'by_family': dict(Counter(r['family'] for r in accepted)), 'by_representation': dict(Counter(r['representation'] for r in accepted)),
               'drops': dict(drop), 'overlap_hits_by_partition': dict(overlap_hits), 'stages_by_family': {k: dict(v) for k, v in stage.items()}, 'candidates_generated': total_cand, 'generation_wall_seconds': total_wall,
               'verified_unique_parents_per_gpu_hour': len(accepted) * 3600 / total_wall if total_wall else None, 'model_revision': rev, 'chunks': len(infos)}
    write_json(Path(a.output), {'summary': summary, 'parents': accepted})
    rng = random.Random(20261204); sample = []
    for f in sorted({r['family'] for r in accepted}):
        pool = [r for r in accepted if r['family'] == f]; rng.shuffle(pool); sample += pool[:3]
    write_json(Path(a.output).with_name('review_sample_private.json'), {'note': 'AUTOMATIC CHECKS ONLY. Not reviewed by the student. Checks: label vs alternate path vs executor; wording numbers == given numbers; Qwen semantic classification; Qwen blind tool+reasoning solves equal the label.',
                                                                    'records': [{k: r[k] for k in ('synthetic_id', 'family', 'statement', 'answer', 'expression', 'reasoning_target', 'intended_quantity', 'checks')} for r in sample]})
    print(json.dumps({k: v for k, v in summary.items() if k != 'stages_by_family'}, ensure_ascii=False)); [print(f, dict(v)) for f, v in sorted(stage.items())]


if __name__ == '__main__': main()
