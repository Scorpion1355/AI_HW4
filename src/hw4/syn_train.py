"""Matched continuation of the mixed step-0069 adapter: real-only control vs 25% verified-synthetic treatment.

Both arms: fresh optimizer/scheduler from the identical adapter, same seed, update count, effective batch (1 x 16),
learning rate, schedule, checkpoint cadence. The real draw sequence is shared: the treatment replaces every 4th draw
(or an evenly spaced subset if the verified pool is smaller than 256) with a synthetic parent of the SAME mode
(tool / reasoning / direct) as the replaced real draw, so mode proportions are identical across arms.
"""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
from .answers import canonical
from .campaign_train import encode, select_program_parents, supplied_target
from .data import load_train
from .matrix import DIRECT, MODELS, read_split
from .paired import PROMPTS, write_json

TEACHER = 'runs/campaign_teacher_qwen4_v1/fit_verified.json'
INCUMBENT_DATA = 'runs/campaign_distilled_v1/data_summary.json'
INCUMBENT_CONFIG = 'runs/campaign_distilled_v1/config.json'
MODE_OF = {'supplied_steps': 'reasoning', 'verified_expression': 'tool', 'answer_only': 'direct'}


def real_items(tok, manifest):
    fit = set(manifest['splits']['fit']); rows = [r for r in load_train('data/train.csv') if r['id'] in fit]
    if len(rows) != 1102: raise ValueError('unexpected fit size')
    src = Path(TEACHER); inc = json.loads(Path(INCUMBENT_CONFIG).read_text(encoding='utf-8'))
    if hashlib.sha256(src.read_bytes()).hexdigest() != inc['teacher_sha256']: raise ValueError('teacher file differs from the incumbent training teacher')
    data = json.loads(src.read_text(encoding='utf-8')); teacher = {}
    if data['split_hash'] != manifest['_verified_sha256']: raise ValueError('teacher split mismatch')
    for r in data['records']:
        if r['id'] not in fit or r['id'] in teacher or r['status'] != 'verified': raise ValueError('invalid teacher provenance')
        teacher[r['id']] = r['payload']
    selected = select_program_parents(rows, teacher); out = {}; counts = {'supplied_steps': 0, 'answer_only': 0, 'verified_expression': 0}
    for row in rows:
        q, target, mode = supplied_target(row)
        if row['id'] in selected: q = PROMPTS['tool'].format(statement=row['statement']); target = json.dumps(teacher[row['id']], ensure_ascii=False, separators=(',', ':')); mode = 'verified_expression'
        try: item = encode(tok, q, target)
        except ValueError:
            if mode != 'supplied_steps': raise
            q, target, mode = DIRECT.format(statement=row['statement']), canonical(row['answer']), 'answer_only'; item = encode(tok, q, target)
        counts[mode] += 1; out[row['id']] = {'item': item, 'mode': MODE_OF[mode]}
    ref = json.loads(Path(INCUMBENT_DATA).read_text(encoding='utf-8'))['mode_counts']
    if counts != ref: raise ValueError(f'real item reconstruction differs from the incumbent training data: {counts} vs {ref}')
    return out


def synthetic_item(tok, rec, mode):
    if mode == 'tool': q = PROMPTS['tool'].format(statement=rec['statement']); t = json.dumps({'expression': rec['expression'], 'representation': rec['representation']}, ensure_ascii=False, separators=(',', ':'))  # same key order as the real (sorted-key) teacher targets
    elif mode == 'reasoning': q = PROMPTS['reasoning'].format(statement=rec['statement']); t = rec['reasoning_target']
    else: q = DIRECT.format(statement=rec['statement']); t = canonical(rec['answer'])
    return encode(tok, q, t)


def build_plan(real, synth, seed, updates, batch=16):
    ids = sorted(real); random.Random(seed).shuffle(ids); n = updates * batch; draws = ids[:n]
    quarter = [p for p in range(n) if p % 4 == 3]
    k = min(len(synth), len(quarter)); pos = [quarter[int(i * len(quarter) / k)] for i in range(k)] if k else []
    syn = sorted(synth, key=lambda r: hashlib.sha256((str(seed) + r['synthetic_id']).encode()).hexdigest())[:k]
    return draws, dict(zip(pos, syn))


def summarize(arm, draws, replaced, real, tok, synth_items):
    modes = {'tool': 0, 'reasoning': 0, 'direct': 0}; toks = comp = 0; real_parents = set(); syn_parents = []
    for p, rid in enumerate(draws):
        if p in replaced: it = synth_items[p]; syn_parents.append(replaced[p]['synthetic_id']); mode = it['mode']; item = it['item']
        else: it = real[rid]; mode = it['mode']; item = it['item']; real_parents.add(rid)
        modes[mode] += 1; toks += len(item['input_ids']); comp += sum(t != -100 for t in item['labels'])
    return {'arm': arm, 'draws': len(draws), 'unique_real_parents': len(real_parents), 'unique_synthetic_parents': len(set(syn_parents)), 'synthetic_draws': len(syn_parents), 'mode_counts': modes, 'training_tokens': toks, 'completion_tokens': comp}


def adapter_delta(init_dir, final_dir):
    from safetensors.torch import load_file
    a = load_file(str(Path(init_dir) / 'adapter_model.safetensors')); b = load_file(str(Path(final_dir) / 'adapter_model.safetensors'))
    if set(a) != set(b): raise ValueError('adapter tensor names differ')
    import torch
    d2 = sum(float(((b[k].float() - a[k].float()) ** 2).sum()) for k in a); n2 = sum(float((a[k].float() ** 2).sum()) for k in a)
    mx = max(float((b[k].float() - a[k].float()).abs().max()) for k in a)
    return {'weights_changed': mx > 0, 'delta_l2': d2 ** .5, 'init_l2': n2 ** .5, 'delta_max_abs': mx, 'tensors': len(a)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--arm', choices=['control', 'treatment'], required=True); ap.add_argument('--pool', required=True); ap.add_argument('--init-adapter', required=True)
    ap.add_argument('--output', required=True); ap.add_argument('--seed', type=int, default=20261204); ap.add_argument('--updates', type=int, default=64); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--resume', action='store_true'); ap.add_argument('--plan-only', action='store_true'); ap.add_argument('--deadline-epoch', type=float, default=0); a = ap.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    from peft import PeftModel, prepare_model_for_kbit_training
    from .campaign_eval import adapter_hash
    manifest = read_split(a.manifest); modelid, revision = MODELS['gemma']
    tok = AutoTokenizer.from_pretrained(modelid, revision=revision, local_files_only=True)
    real = real_items(tok, manifest); synth = json.loads(Path(a.pool).read_text(encoding='utf-8'))['parents']
    draws, replaced = build_plan(real, synth, a.seed, a.updates)
    if a.arm == 'control': replaced = {}
    synth_items = {p: {'item': synthetic_item(tok, rec, real[draws[p]]['mode']), 'mode': real[draws[p]]['mode']} for p, rec in replaced.items()}
    items = [synth_items[p]['item'] if p in replaced else real[rid]['item'] for p, rid in enumerate(draws)]
    info = summarize(a.arm, draws, replaced, real, tok, synth_items)
    info.update(seed=a.seed, updates=a.updates, lr=a.lr, pool_sha256=hashlib.sha256(Path(a.pool).read_bytes()).hexdigest(), synthetic_fraction=len(replaced) / len(draws), pool_parents=len(synth))
    if a.smoke: items = items[:32]; info['smoke_items'] = len(items)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True); write_json(out / 'data_summary.json', info); print(json.dumps(info), flush=True)
    write_json(out / 'plan_private.json', {'draws': draws, 'replaced': {str(p): r['synthetic_id'] for p, r in replaced.items()}, 'modes': [real[r]['mode'] for r in draws]})
    if a.plan_only: return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    torch.manual_seed(a.seed); random.seed(a.seed)
    updates = math.ceil(len(items) / 16); init_hash = adapter_hash(a.init_adapter)
    cfg = {'split_hash': manifest['_verified_sha256'], 'arm': a.arm, 'seed': a.seed, 'lr': a.lr, 'updates': updates, 'accumulation': 16, 'batch': 1, 'warmup_updates': math.ceil(updates * .05), 'weight_decay': .01, 'clip': 1.0,
           'init_adapter_sha256': init_hash, 'pool_sha256': info['pool_sha256'], 'smoke': a.smoke, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'torch': torch.__version__}
    cf = out / 'config.json'
    if cf.exists():
        if not a.resume or json.loads(cf.read_text(encoding='utf-8')) != cfg: raise ValueError('resume configuration mismatch (or run exists without --resume)')
    else: write_json(cf, cfg)
    cps = sorted(q for q in (out / 'checkpoints').glob('step-*') if (q / 'complete.json').exists()) if (out / 'checkpoints').exists() else []
    latest = cps[-1] if cps else None
    model = AutoModelForImageTextToText.from_pretrained(modelid, revision=revision, local_files_only=True, device_map='auto', quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(model, (latest / 'adapter') if latest else a.init_adapter, is_trainable=True)
    trainable = [(n, v) for n, v in model.named_parameters() if v.requires_grad]
    if not trainable or any('lora_' not in n or 'language_model.layers.' not in n or any(x in n for x in ('vision_tower', 'multi_modal_projector', 'embed_tokens', 'lm_head')) for n, _ in trainable): raise ValueError('unexpected trainable module')
    optim = torch.optim.AdamW((v for _, v in trainable), lr=a.lr, weight_decay=.01); sched = get_cosine_schedule_with_warmup(optim, cfg['warmup_updates'], updates)
    begin = 0; done = 0; prior = 0.0
    if latest:
        st = torch.load(latest / 'state.pt', map_location='cpu', weights_only=False); optim.load_state_dict(st['optimizer']); sched.load_state_dict(st['scheduler']); torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state_all(st['cuda_rng'])
        begin = st['next_row']; done = st['updates']; prior = st['seconds']
    if begin >= len(items): print(json.dumps({'already_complete': True}), flush=True); return
    model.train(); optim.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter(); acc = 0.0; an = 0; secs = prior
    for i in range(begin, len(items)):
        x = torch.tensor([items[i]['input_ids']], device=model.device); y = torch.tensor([items[i]['labels']], device=model.device)
        if not y.ne(-100).any() or y[0, -1].item() != tok.eos_token_id: raise ValueError('loss mask invalid')
        o = model(input_ids=x, attention_mask=torch.ones_like(x), labels=y); loss = o.loss
        if not torch.isfinite(loss).item(): raise RuntimeError('nonfinite loss')
        (loss / min(16, len(items) - (i // 16) * 16)).backward(); acc += float(loss.detach().cpu()); an += 1
        if (i + 1) % 16 == 0 or i + 1 == len(items):
            grads = [v.grad for _, v in trainable if v.grad is not None]
            if not grads or any(not torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads): raise RuntimeError('invalid gradients')
            gn = float(torch.nn.utils.clip_grad_norm_((v for _, v in trainable), 1.0, error_if_nonfinite=True)); optim.step(); sched.step(); optim.zero_grad(set_to_none=True); done += 1
            secs = prior + time.perf_counter() - start; ml = acc / an; acc = 0.0; an = 0
            with open(out / 'losses.jsonl', 'a', encoding='utf-8') as f: f.write(json.dumps({'update': done, 'mean_loss': ml, 'grad_norm': gn, 'lr': sched.get_last_lr()[0], 'seconds': secs}) + '\n')
            if done % 8 == 0 or i + 1 == len(items):
                cp = out / 'checkpoints' / f'step-{done:04d}'; cp.mkdir(parents=True, exist_ok=True); model.save_pretrained(cp / 'adapter', safe_serialization=True)
                torch.save({'optimizer': optim.state_dict(), 'scheduler': sched.state_dict(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(), 'next_row': i + 1, 'updates': done, 'seconds': secs}, cp / 'state.pt')
                write_json(cp / 'complete.json', {'rows': i + 1, 'updates': done})
                for old in sorted((out / 'checkpoints').glob('step-*'))[:-1]:
                    if (old / 'state.pt').exists(): (old / 'state.pt').unlink()
                write_json(out / 'progress.json', {'rows': i + 1, 'total': len(items), 'updates': done, 'of': updates, 'seconds': secs, 'last_mean_loss': ml})
            print(json.dumps({'updates': done, 'of': updates, 'mean_loss': round(ml, 4), 'seconds': round(secs)}), flush=True)
            if a.deadline_epoch and time.time() > a.deadline_epoch: print(json.dumps({'stopped_at_deadline': done}), flush=True); raise SystemExit(97)
    res = {'items': len(items), 'updates': done, 'seconds': secs, 'peak_vram_bytes': torch.cuda.max_memory_allocated(), 'final_checkpoint': f'step-{done:04d}'}
    res.update(adapter_delta(Path(a.init_adapter), out / 'checkpoints' / f'step-{done:04d}' / 'adapter'))
    if not res['weights_changed']: raise RuntimeError('adapter weights unchanged after training')
    res['final_adapter_sha256'] = adapter_hash(out / 'checkpoints' / f'step-{done:04d}' / 'adapter'); res['init_adapter_sha256'] = init_hash
    write_json(out / 'complete.json', res); print(json.dumps(res), flush=True)


if __name__ == '__main__': main()
