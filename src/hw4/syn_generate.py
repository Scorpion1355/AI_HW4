"""Resumable synthetic-pool generation with a LOCAL open model (cached Qwen3-4B-Instruct-2507).

Stages per candidate (all machinery; no problem text is authored by the coding assistant):
 1. deterministic content (syn_families): parameters, label (+ independent alternate label), executor-checked expression
 2. Qwen writes Ukrainian wording from an English content specification
 3. deterministic wording checks (script, numbers multiset equals the given numbers, no markup)
 4. structured semantic check by Qwen (classify the asked quantity / attributes from the wording alone, label hidden)
 5. blind tool solve and blind reasoning solve by Qwen (label hidden); both must equal the label
Records are written per chunk (resumable). Assembly/dedup is a separate CPU command.
"""
import argparse, hashlib, json, os, re, time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from . import syn_families as sf
from .answers import canonical, extract
from .expression import execute
from .paired import PROMPTS, strict_tool, write_json

CHUNK = 48
BRIEF = 'Be extremely brief: write at most three short sentences of working (one short line each), then the final line. Plain text only: no markdown, no LaTeX, no bold, no lists. Reply in Ukrainian.\n\n'
# Families whose target expression needs a non-obvious grammar idiom: a failed blind TOOL solve there measures Qwen's grammar skill, not the wording.
TOOL_BLIND_OPTIONAL = {'count_list', 'count_range', 'extreme_multiple', 'round_place', 'round_estimate'}
BATCH = 16
GEN_SAMPLING = {'do_sample': True, 'temperature': 0.7, 'top_p': 0.9, 'top_k': 50}
ATTR_OPTIONS = {'rule': ['nearest', 'down', 'up'], 'place': ['tens', 'hundreds', 'thousands', 'ten_thousands', 'hundred_thousands'], 'op': ['sum', 'difference', 'multiply', 'divide'],
                'kind': ['smallest', 'largest'], 'digits': ['2', '3', '4']}
WORDING = ('You are an author of school mathematics problems for pupils aged 10-12.\nWrite ONE self-contained problem in Ukrainian based on this specification of its mathematical content:\n\n{spec}\n\n'
           'Setting: {theme}.\n\nRules:\n- Write the whole problem in Ukrainian (Cyrillic letters only; no English words, no Latin letters).\n'
           '- Write every number with digits. The text must contain exactly these numbers and no other numbers or digits anywhere: {given}.\n'
           '- Do not state the answer. Give no hint, no solution and no explanation.\n- The problem must clearly ask for exactly the quantity described in the specification and nothing else.\n- Output only the text of the problem.')
SEMANTIC = ('Below is a school mathematics problem in Ukrainian. Do NOT solve it. Classify what it asks and reply with one JSON object only.\n\nProblem:\n{text}\n\nJSON fields:\n"asked": one of {asked}\n{attrs}'
            'Meaning of the "asked" values: rounded_value = a single natural number rounded to a place value; estimate_result = the sum or difference of numbers after each is rounded; '
            'count_multiples_in_range = how many numbers in a range are divisible by a number; count_listed_divisible = how many of the listed numbers are divisible by a number; '
            'extreme_multiple = the smallest or largest n-digit number divisible by a number; improper_fraction = a mixed number converted to an improper fraction; '
            'fraction_share = an equal share whose requested answer format is a common fraction; scaled_decimal = a decimal multiplied or divided by 10, 100 or 1000; decimal_quotient = an exact quotient whose requested answer format is a decimal number (even if the story is about sharing); '
            'arithmetic_mean = the average of given numbers; missing_value = a missing number when the mean is given; other = none of these.\n'
            'Definitions for the other fields: rule: nearest = ordinary rounding to the closest multiple; down = rounded down (floor); up = rounded up (ceiling). place: tens=10, hundreds=100, thousands=1000, ten_thousands=10000 (tens of thousands), hundred_thousands=100000. '
            'op: sum/difference/multiply/divide as requested. kind: smallest or largest. digits: how many digits the requested number has.\nChoose every value from the problem text only.')


def norm_text(s): return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', s.lower())).strip()


def wording_checks(text, c):
    bad = []
    if not (25 <= len(text) <= 520): bad.append('length')
    if re.search(r'[`*#$\\|<>{}\[\]]', text) or re.search(r'^\s*[-•]\s', text, re.M): bad.append('markup')
    letters = re.findall(r'[^\W\d_]', text)
    if re.search(r'[A-Za-z]', text): bad.append('latin')
    if re.search(r'[　-鿿가-힯]', text): bad.append('cjk')
    if letters and sum(bool(re.match(r'[Ѐ-ӿ]', x)) for x in letters) / len(letters) < .9: bad.append('script')
    if sf.numbers_in(text) != Counter(c['given']): bad.append('numbers_mismatch')
    if not re.search(r'[?]|[Зз]найд|[Оо]бчисл|[Вв]изнач|[Зз]апиш|[Оо]круг|[Сс]коль|[Вв]кажи|[Пп]оклад', text): bad.append('no_ask')
    return bad


def blind_gen_fn(torch, tok, model):
    def run(users, max_new, sample, prefill='', seed=0):
        outs = [None] * len(users); order = sorted(range(len(users)), key=lambda i: -len(users[i]))
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            texts = [tok.apply_chat_template([{'role': 'user', 'content': users[i]}], tokenize=False, add_generation_prompt=True) + prefill for i in idx]
            enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
            torch.manual_seed(seed + s); torch.cuda.manual_seed_all(seed + s)
            with torch.inference_mode(): y = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **(sample or {'do_sample': False}))
            gen = y[:, enc['input_ids'].shape[1]:]
            eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
            for row, i in zip(gen, idx):
                ids = row.tolist(); stop = next((k for k, t in enumerate(ids) if t in eos), None)
                outs[i] = {'text': tok.decode(ids if stop is None else ids[:stop], skip_special_tokens=True), 'truncated': stop is None, 'tokens': len(ids) if stop is None else stop}
        return outs
    return run


def semantic_prompt(text, c):
    names = sorted(c['attrs'])
    attrs = ''.join(f'"{n}": one of {ATTR_OPTIONS[n]}\n' for n in names)
    return SEMANTIC.format(text=text, asked=sf.ASKED_KEYS, attrs=attrs)


def parse_json(text):
    try: v = json.loads(text)
    except ValueError: return None
    return v if isinstance(v, dict) else None


def process_chunk(gen, chunk_index, cands, seed_base):
    t = Counter(); rec = []
    for c in cands: c['checks'] = {}
    # content verification (deterministic, independent of Qwen)
    for c in cands:
        out = execute({'representation': c['representation'], 'expression': c['expression']})
        c['checks']['content_alt_equal'] = c['answer'] == c['alt_answer']
        c['checks']['content_executor_equal'] = out.get('answer') == c['answer']
        c['checks']['content_canonical'] = canonical(c['answer']) == c['answer']
    live = [c for c in cands if all(c['checks'][k] for k in ('content_alt_equal', 'content_executor_equal', 'content_canonical'))]
    b = time.perf_counter()
    w = gen([WORDING.format(spec=c['spec'], theme=c['theme'], given=', '.join(c['given'])) for c in live], 220, GEN_SAMPLING, '', seed_base + 11)
    t['wording_s'] += time.perf_counter() - b
    for c, o in zip(live, w):
        c['wording'] = o['text'].strip().strip('"«»').strip(); c['wording_truncated'] = o['truncated']; c['wording_tokens'] = o['tokens']
        bad = wording_checks(c['wording'], c) + (['truncated'] if o['truncated'] else [])
        c['checks']['wording_deterministic'] = not bad; c['checks']['wording_reasons'] = bad
    live = [c for c in live if c['checks']['wording_deterministic']]
    b = time.perf_counter()
    sem = gen([semantic_prompt(c['wording'], c) for c in live], 80, None, '{', seed_base + 12)
    t['semantic_s'] += time.perf_counter() - b
    for c, o in zip(live, sem):
        v = parse_json('{' + o['text']) if not o['truncated'] else None
        ok = v is not None and str(v.get('asked')) == c['asked'] and all(str(v.get(n)).lower() == str(val).lower() for n, val in c['attrs'].items())
        c['checks']['semantic_ok'] = bool(ok); c['semantic_raw'] = v
    live = [c for c in live if c['checks']['semantic_ok']]
    b = time.perf_counter()
    tool = gen([PROMPTS['tool'].format(statement=c['wording']) for c in live], 96, None, '{', seed_base + 13)
    t['blind_tool_s'] += time.perf_counter() - b
    b = time.perf_counter()
    red = gen([BRIEF + PROMPTS['reasoning'].format(statement=c['wording']) for c in live], 360, None, '', seed_base + 14)
    t['blind_reason_s'] += time.perf_counter() - b
    for c, o1, o2 in zip(live, tool, red):
        payload, err = strict_tool('{' + o1['text'])
        res = execute(payload) if payload else {'error': err}
        c['blind_tool'] = {'payload': payload, 'result': res.get('answer'), 'error': res.get('error')}
        c['checks']['blind_tool_equals_label'] = res.get('answer') == c['answer'] and not o1['truncated']
        txt = o2['text'].strip(); ok = False; reasons = []
        if o2['truncated']: reasons.append('truncated')
        if re.search(r'[`*#$\\|<>{}]|[A-Za-z]', txt): reasons.append('markup_or_latin')
        try: ans = extract(txt)
        except ValueError: ans = None; reasons.append('no_final')
        if ans is not None and ans != c['answer']: reasons.append('wrong')
        if len(txt.splitlines()) > 8: reasons.append('long')
        ok = not reasons
        c['blind_reason'] = {'text': txt if ok else None, 'answer': ans, 'reasons': reasons}
        c['checks']['blind_reason_equals_label'] = ok
    for c in cands:
        c['verified'] = all(c['checks'].get(k) for k in ('content_alt_equal', 'content_executor_equal', 'content_canonical', 'wording_deterministic', 'semantic_ok', 'blind_reason_equals_label')) and (c['family'] in TOOL_BLIND_OPTIONAL or bool(c['checks'].get('blind_tool_equals_label')))
    return {'seconds': dict(t), 'n': len(cands), 'verified': sum(c['verified'] for c in cands)}


def load_model(qwen='artifacts/qwen3-4b-teacher'):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    rev = Path(qwen, '.cache/huggingface/download/config.json.metadata').read_text(encoding='utf-8').splitlines()[0].strip()
    tok = AutoTokenizer.from_pretrained(qwen, local_files_only=True); tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(qwen, local_files_only=True, device_map='auto', quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16)
    model.eval(); return torch, tok, model, rev


def pool_dir(a): return Path(a.output)


def count_verified(out):
    n = 0
    for f in sorted(out.glob('chunk_*.json')): n += sum(c['verified'] for c in json.loads(f.read_text(encoding='utf-8'))['candidates'])
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', default='runs/syn_v1/pool'); ap.add_argument('--chunks', type=int, required=True, help='generate chunks [0, N)'); ap.add_argument('--enabled', help='json file with enabled family list')
    ap.add_argument('--deadline-epoch', type=float, default=0); ap.add_argument('--stop-verified', type=int, default=0); a = ap.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    out = pool_dir(a); out.mkdir(parents=True, exist_ok=True)
    enabled = set(json.loads(Path(a.enabled).read_text(encoding='utf-8'))['families']) if a.enabled else None
    todo = [k for k in range(a.chunks) if not (out / f'chunk_{k:05d}.json').exists()]
    if not todo: print(json.dumps({'nothing_to_do': True}), flush=True); return
    torch, tok, model, rev = load_model()
    gen = blind_gen_fn(torch, tok, model)
    cfg = {'model': 'Qwen/Qwen3-4B-Instruct-2507', 'revision': rev, 'generator_version': sf.VERSION, 'chunk': CHUNK, 'batch': BATCH, 'sampling_wording': GEN_SAMPLING, 'enabled_families': sorted(enabled) if enabled else 'all', 'precision': 'NF4 BF16',
           'prompts_sha256': hashlib.sha256((WORDING + SEMANTIC).encode()).hexdigest(), 'torch': torch.__version__}
    write_json(out / ('config_%s.json' % hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]), cfg)
    for k in todo:
        if a.deadline_epoch and time.time() > a.deadline_epoch: print(json.dumps({'stopped_at_deadline': k}), flush=True); return
        if a.stop_verified and count_verified(out) >= a.stop_verified: print(json.dumps({'stop_verified_reached': count_verified(out)}), flush=True); return
        b = time.perf_counter()
        cands = [sf.make_candidate(k * CHUNK + j, enabled) for j in range(CHUNK)]
        info = process_chunk(gen, k, cands, seed_base=1000003 * (k + 1))
        info.update(chunk=k, wall_seconds=time.perf_counter() - b, model_revision=rev, gen_seed_base=1000003 * (k + 1))
        write_json(out / f'chunk_{k:05d}.json', {'info': info, 'candidates': cands})
        with open(out / 'chunks.log.jsonl', 'a', encoding='utf-8') as f: f.write(json.dumps(info) + '\n')
        print(json.dumps(info), flush=True)


if __name__ == '__main__': main()
