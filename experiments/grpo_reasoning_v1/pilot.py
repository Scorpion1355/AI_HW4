"""Single-process, deadline-bound, resumable matched reasoning GRPO pilot.

Run with PYTHONPATH=src. Logs and public metrics contain aggregates only.
Private records are under the ignored runs directory. Never reads test.csv.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hw4.answers import canonical
from hw4.campaign_eval import adapter_hash
from hw4.matrix import read_split
from hw4.paired import PROMPTS, interpret, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/grpo_reasoning_v1'
ADAPTER = ROOT / 'runs/syn_v1/arm_control_s1/checkpoints/step-0064/adapter'
MANIFEST = ROOT / 'artifacts/split-v2.json'
MODEL = 'google/gemma-3-4b-it'
REV = '093f9f388b31de276ce2de164bdc2081324b9767'
ADAPTER_HASH = '43c7735f4cb3512ac7c9b04192673f2409d226e785843a739af230515f25756e'
SPLIT_HASH = 'cfd87e2b33a6011ef361cc4b900294e0ca5b52e64c7030d19fb6373e0eabaa15'
TZ = ZoneInfo('Europe/Kyiv')
# Owner authorized advancing the originally registered 22:00 start on Dec 11.
START = datetime(2026, 12, 11, 19, 33, tzinfo=TZ).timestamp()
END = datetime(2026, 12, 12, 8, 30, tzinfo=TZ).timestamp()
SEED = 421


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows():
    # Explicitly request only fields needed by the pilot; never consume other targets.
    with (ROOT / 'data/train.csv').open(encoding='utf-8-sig', newline='') as f:
        return {r['id']: {k: r[k] for k in ('id', 'skill', 'statement', 'answer')} for r in csv.DictReader(f)}


def choose_parents(rows, fit):
    groups = defaultdict(list)
    for ident in fit:
        groups[rows[ident]['skill']].append(ident)
    if len(fit) != 1102 or len(groups) > 128:
        raise ValueError('unexpected fit population')
    rng = random.Random(SEED)
    for skill in sorted(groups):
        groups[skill].sort(); rng.shuffle(groups[skill])
    # Hamilton apportionment with one minimum per skill; seeded tie ordering.
    target = {s: max(1, math.floor(128 * len(v) / len(fit))) for s, v in groups.items()}
    rank = list(sorted(groups)); rng.shuffle(rank); rank = {s: i for i, s in enumerate(rank)}
    while sum(target.values()) < 128:
        s = max(groups, key=lambda x: (128 * len(groups[x]) / len(fit) - target[x], -rank[x]))
        target[s] += 1
    while sum(target.values()) > 128:
        candidates = [s for s in groups if target[s] > 1]
        s = min(candidates, key=lambda x: (128 * len(groups[x]) / len(fit) - target[x], rank[x]))
        target[s] -= 1
    selected = [i for s in sorted(groups) for i in groups[s][:target[s]]]
    rng.shuffle(selected)
    assert len(selected) == len(set(selected)) == 128 and set(selected) <= set(fit)
    return selected, target


def advantages(rewards):
    if len(rewards) != 4 or any(x not in (0, 1) for x in rewards): raise ValueError('bad reward group')
    mean = sum(rewards) / 4
    std = math.sqrt(sum((x-mean)**2 for x in rewards) / 4)
    return [(x-mean) / (std + 1e-8) if std else 0.0 for x in rewards]


def freeze():
    manifest = read_split(MANIFEST)
    if manifest['_verified_sha256'] != SPLIT_HASH or adapter_hash(ADAPTER) != ADAPTER_HASH:
        raise ValueError('frozen split or starting adapter differs')
    rows = read_rows(); ids, allocation = choose_parents(rows, manifest['splits']['fit'])
    prompt_hash = hashlib.sha256(PROMPTS['reasoning'].encode('utf-8')).hexdigest()
    config = {'model': MODEL, 'revision': REV, 'tokenizer_revision': REV, 'starting_adapter_sha256': ADAPTER_HASH,
      'split_sha256': SPLIT_HASH, 'prompt_sha256': prompt_hash, 'extractor_sha256': sha(ROOT/'src/hw4/answers.py'),
      'paired_interpreter_sha256': sha(ROOT/'src/hw4/paired.py'), 'worker_sha256': sha(__file__),
      'seed': SEED, 'precision': 'NF4 BF16', 'sampling': {'temperature': .8, 'top_p': .95, 'samples': 4, 'max_new_tokens': 192},
      'evaluation': {'do_sample': False, 'max_new_tokens': 192, 'partition': 'validation'},
      'algorithm': {'epsilon': .2, 'learning_rate': 1e-6, 'max_grad_norm': 1.0, 'kl_coefficient': 0.0,
        'groups_per_update': 4, 'microbatch': 1, 'weight_decay': 0.0, 'advantage': 'population standard deviation with epsilon 1e-8'},
      'planned_parent_count': 128, 'maximum_updates': 32, 'window': '2026-12-11 19:33 to 2026-12-12 08:30 Europe/Kyiv',
      'window_amendment': 'Owner advanced start from 22:00; original config preserved in config_original_2200.json',
      'zero_kl_rationale': 'bounded outcome-reward pilot, no extra reference-model memory or KL shaping'}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, obj in [('config.json', config), ('fit_ids_private.json', {'ids': ids, 'skill_counts': allocation})]:
        p = OUT / name
        if p.exists() and json.loads(p.read_text(encoding='utf-8')) != obj: raise ValueError('existing run configuration mismatch')
        if not p.exists(): write_json(p, obj)
    return manifest, rows, ids


def gpu_free():
    try:
        import psutil
        own = os.getpid()
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            if proc.info['pid'] == own or 'python' not in (proc.info['name'] or '').lower(): continue
            cmd = proc.info['cmdline']
            if cmd is None: return False
            text = ' '.join(cmd).lower()
            # Account for a known experiment worker between GPU operations on WDDM.
            if any(x in text for x in ('hw4', 'homework4', 'campaign', 'candidate', 'train', 'infer', 'jupyter', 'gpu', 'executable_review')): return False
            if len(cmd) >= 2 and cmd[1] in ('-', '-c'): return False
        p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15, check=True)
        q = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15, check=True)
        pids = [int(x.strip()) for x in p.stdout.splitlines() if x.strip().isdigit()]
        usage = [int(x.strip()) for x in q.stdout.splitlines() if x.strip().isdigit()]
        # On Windows WDDM this query includes desktop graphics processes.
        desktop = {'shellhost.exe','crossdeviceresume.exe','explorer.exe','msedgewebview2.exe','code.exe',
            'chatgpt.exe','codex-computer-use-swift.exe','yourphoneappproxyhost.exe','phoneexperiencehost.exe',
            'spotify.exe','opera.exe','whatsapp.root.exe','copilotapp.exe','copilotapphost.exe',
            'shellexperiencehost.exe','lockapp.exe','textinputhost.exe','nvidia overlay.exe','wallpaper64.exe',
            'startmenuexperiencehost.exe','searchhost.exe','dwm.exe','applicationframehost.exe'}
        for pid in pids:
            if pid == own: continue
            try:
                if psutil.Process(pid).name().lower() not in desktop: return False
            except psutil.NoSuchProcess: continue
        # WDDM may suppress compute PIDs; reserve the device on substantial memory use.
        return bool(usage) and max(usage) < 2500
    except (OSError, ValueError, subprocess.SubprocessError, psutil.Error):
        return False


def record_status(**extra):
    value = {'time_kyiv': datetime.now(TZ).isoformat(), **extra}
    write_json(OUT/'status.json', value)
    print(json.dumps(value), flush=True)


def enforce_deadline():
    time.sleep(max(0, END-time.time()))
    try:
        m = read_split(MANIFEST); summary = summarize(m['splits']['validation'], read_rows(), 'deadline')
        (OUT/'RESULT.md').write_text(f"# GRPO reasoning pilot: interrupted at deadline\n\nPaired validation completed: {summary['paired_denominator']}/306. See metrics.json and complete checkpoints.\n",encoding='utf-8')
        record_status(state='deadline', gpu_worker_stopped=True, note='Last completed checkpoint and per-ID evaluations preserved; partial work may be lost.')
    finally: os._exit(97)


def load_model(adapter, trainable):
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    m = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, local_files_only=True, device_map='auto',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), dtype=torch.bfloat16)
    if m.config._commit_hash != REV: raise ValueError('base revision mismatch')
    if trainable:
        m.config.use_cache = False
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    m = PeftModel.from_pretrained(m, str(adapter), is_trainable=trainable)
    if trainable:
        m.train()  # Activates gradient checkpointing for the differentiable forwards.
        for module in m.modules():
            if isinstance(module, torch.nn.Dropout): module.eval()
    else:
        m.eval()
    return tok, m


def prompt_tokens(tok, model, statement):
    return tok.apply_chat_template([{'role':'user', 'content':PROMPTS['reasoning'].format(statement=statement)}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(model.device)


def generate(tok, model, row, sample):
    import torch
    x = prompt_tokens(tok, model, row['statement']); start = time.perf_counter()
    kwargs = {'max_new_tokens':192, 'do_sample':sample, 'return_dict_in_generate':True}
    if sample: kwargs.update(temperature=.8, top_p=.95)
    # Generation must use cache and eval mode; restore checkpoint-enabled train mode for GRPO.
    was_training = model.training
    model.eval()
    with torch.inference_mode(): y = model.generate(**x, use_cache=True, **kwargs)
    if was_training:
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout): module.eval()
    torch.cuda.synchronize(); sec = time.perf_counter()-start
    # A tensor created in inference_mode cannot be saved for a later backward pass.
    seq = y.sequences[0].clone(); tokens = seq[x['input_ids'].shape[1]:]
    if not len(tokens): raise RuntimeError('empty token generation')
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    truncated = len(tokens) >= 192 and int(tokens[-1]) not in eos
    result = interpret('reasoning', tok.decode(tokens, skip_special_tokens=True), truncated, False)
    result['seconds'] = sec
    return seq, x['input_ids'].shape[1], result


def completion_logps(model, seq, prefix):
    import torch
    if prefix < 1 or prefix >= len(seq): raise ValueError('empty completion mask')
    x = seq.unsqueeze(0)
    # No padding: loss only on completion positions including emitted EOS.
    logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, prefix-1:-1, :]
    labels = seq[prefix:]
    selected = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1).float()
    logp = selected - torch.logsumexp(logits.float(), dim=-1)
    if len(logp) != len(seq)-prefix or not torch.isfinite(logp).all(): raise RuntimeError('invalid completion log probabilities')
    return logp


def group(tok, model, row):
    import torch
    completions = []; gold = canonical(row['answer'])
    for _ in range(4):
        seq, prefix, result = generate(tok, model, row, True)
        reward = int(result['status'] == 'ok' and result['answer'] == gold)
        with torch.no_grad(): old = completion_logps(model, seq, prefix).detach()
        completions.append((seq.detach(), prefix, old, reward))
    return completions


def update(model, optim, groups):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    if not params: raise RuntimeError('no trainable adapter')
    optim.zero_grad(set_to_none=True); losses = []
    for g in groups:
        adv = advantages([x[3] for x in g])
        for (seq, prefix, old, _), a in zip(g, adv):
            if not a: continue
            new = completion_logps(model, seq, prefix)
            ratio = torch.exp(new-old)
            if not torch.isfinite(ratio).all(): raise RuntimeError('nonfinite ratio')
            term = torch.minimum(ratio*a, torch.clamp(ratio, .8, 1.2)*a)
            loss = -term.mean() / (len(groups)*4)
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); losses.append(float(loss.detach().cpu()))
    if not losses: return {'mixed':0, 'loss':0., 'gradient_norm':0., 'changed':False}
    grads = [p.grad for p in params if p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads): raise RuntimeError('nonfinite or missing gradients')
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    if norm <= 0: raise RuntimeError('mixed-reward group has zero gradient')
    # Only snapshot one parameter with a nonzero gradient, on CPU, for the smoke assertion.
    probe = next(p for p in params if p.grad is not None and torch.count_nonzero(p.grad))
    before = probe.detach().cpu().clone()
    optim.step(); changed = not torch.equal(before, probe.detach().cpu())
    return {'mixed':sum(len(set(x[3] for x in g)) > 1 for g in groups), 'loss':sum(losses), 'gradient_norm':norm, 'changed':changed}


def save_checkpoint(model, optim, update_num, groups_mixed, groups_seen, seconds):
    import torch
    cp = OUT/'checkpoints'/f'step-{update_num:04d}'
    if cp.exists(): raise ValueError('checkpoint already exists')
    cp.mkdir(parents=True)
    model.save_pretrained(cp/'adapter', safe_serialization=True)
    torch.save({'optimizer': optim.state_dict(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
       'update': update_num, 'groups_mixed': groups_mixed, 'groups_seen': groups_seen, 'training_seconds': seconds}, cp/'state.pt')
    write_json(cp/'complete.json', {'update':update_num, 'adapter_sha256':adapter_hash(cp/'adapter')})


def result_path(arm, ident):
    return OUT/'records'/arm/(hashlib.sha256(ident.encode()).hexdigest()+'.json')


def evaluate(tok, model, ids, rows, arm):
    for n, ident in enumerate(ids):
        p = result_path(arm,ident)
        if p.exists(): continue
        _, _, r = generate(tok, model, rows[ident], False)
        write_json(p, {'id':ident, 'status':r['status'], 'answer':r.get('answer'), 'truncated':r['truncated'], 'seconds':r['seconds']})
        if (n+1)%25 == 0: record_status(state='evaluating', arm=arm, completed=n+1, total=len(ids))


def summarize(ids, rows, phase):
    results = {}
    for arm in ('starting','trained'):
        recs = {}
        for ident in ids:
            p = result_path(arm,ident)
            if p.exists():
                r = json.loads(p.read_text(encoding='utf-8'))
                if r['id'] != ident: raise ValueError('record ID mismatch')
                recs[ident] = r
        results[arm] = recs
    common = [i for i in ids if i in results['starting'] and i in results['trained']]
    summary = {'phase':phase, 'paired_denominator':len(common), 'expected_denominator':len(ids), 'partial':len(common)!=len(ids)}
    correctness = {}
    for arm in results:
        recs = results[arm]; correctness[arm] = {i: recs[i]['status']=='ok' and recs[i]['answer']==canonical(rows[i]['answer']) for i in common}
        summary[arm] = {'completed':len(recs), 'paired_correct':sum(correctness[arm].values()),
          'correct_on_completed':sum(r['status']=='ok' and r['answer']==canonical(rows[i]['answer']) for i,r in recs.items()),
          'invalid':sum(r['status']!='ok' for r in recs.values()), 'truncated':sum(r['truncated'] for r in recs.values()),
          'generation_seconds':sum(r['seconds'] for r in recs.values())}
    summary['fixed'] = sum(not correctness['starting'][i] and correctness['trained'][i] for i in common)
    summary['broken'] = sum(correctness['starting'][i] and not correctness['trained'][i] for i in common)
    write_json(OUT/'metrics.json', summary)
    return summary


def partial_result(phase):
    m, rows, _ = freeze()
    summary = summarize(m['splits']['validation'], rows, phase)
    (OUT/'RESULT.md').write_text(f"# GRPO reasoning pilot: {phase}\n\nPaired validation completed: {summary['paired_denominator']}/306. See metrics.json and any complete checkpoints. No unmeasured outcome is claimed.\n", encoding='utf-8')


def work():
    import gc
    import torch, transformers, peft, bitsandbytes
    manifest, rows, ids = freeze(); val = manifest['splits']['validation']
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    torch.manual_seed(SEED); random.seed(SEED); torch.cuda.reset_peak_memory_stats()
    write_json(OUT/'runtime.json', {'gpu':torch.cuda.get_device_name(0), 'torch':torch.__version__, 'transformers':transformers.__version__,
       'peft':peft.__version__, 'bitsandbytes':bitsandbytes.__version__, 'precision':'NF4 BF16'})
    decision = OUT/'budget.json'
    if not decision.exists():
        tok, model = load_model(ADAPTER,True); opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-6,weight_decay=0)
        start=time.perf_counter(); smoke=[]
        for ident in ids[:16]:
            smoke.append(group(tok,model,rows[ident]))
            if len(smoke)==8 and any(len(set(x[3] for x in g))>1 for g in smoke): break
        mixed = [g for g in smoke if len(set(x[3] for x in g))>1]
        if not mixed:
            write_json(OUT/'smoke.json',{'parents':len(smoke),'mixed':0,'passed':False,'reason':'all rewards equal; no manufactured examples'})
            partial_result('all 16 smoke groups uninformative')
            record_status(state='stopped_uninformative_smoke',gpu_worker_stopped=True); return
        check=update(model,opt,[mixed[0]])
        if not check['changed']: raise RuntimeError('smoke adapter weights did not change')
        elapsed=time.perf_counter()-start
        write_json(OUT/'smoke.json',{'parents':len(smoke),'mixed':len(mixed),'passed':True,'finite_loss_and_gradients':True,
          'completion_only_no_padding':True,'nonzero_gradient':True,'adapter_weights_changed':True,'seconds':elapsed})
        # Conservative estimate: generation measured on four samples per group, plus equal evaluation work and 30% reserve.
        estimate32 = elapsed/len(smoke)*(128 + 306*2/4)*1.3
        remaining = END-time.time()
        updates = 16 if estimate32 > remaining else 32
        write_json(decision, {'updates':updates,'smoke_seconds':elapsed,'smoke_parents':len(smoke),'estimated_32_seconds':estimate32,
          'remaining_seconds':remaining,'reason':'32-update estimate exceeds remaining window' if updates==16 else '32-update estimate fits remaining window'})
        del smoke, mixed, opt, model, tok; gc.collect(); torch.cuda.empty_cache()
        torch.manual_seed(SEED); random.seed(SEED)  # Restart pilot from the untouched Candidate B checkpoint.
    budget=json.loads(decision.read_text(encoding='utf-8')); updates=budget['updates']
    record_status(state='baseline_evaluation',planned_updates=updates)
    # Match the training preparation path in both arms, including non-quantized dtypes.
    tok,model=load_model(ADAPTER,True); evaluate(tok,model,val,rows,'starting'); del model,tok; gc.collect(); torch.cuda.empty_cache()
    cps=sorted(p for p in (OUT/'checkpoints').glob('step-*') if (p/'complete.json').exists())
    latest=cps[-1] if cps else None
    tok,model=load_model(latest/'adapter' if latest else ADAPTER,True)
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-6,weight_decay=0)
    begin=0; mixed_count=seen=0; prior=0.
    if latest:
        st=torch.load(latest/'state.pt',map_location='cpu',weights_only=False); optim.load_state_dict(st['optimizer']); torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state_all(st['cuda_rng'])
        begin=st['update']; mixed_count=st['groups_mixed']; seen=st['groups_seen']; prior=st['training_seconds']
    start=time.perf_counter()
    for n in range(begin,updates):
        gs=[group(tok,model,rows[i]) for i in ids[n*4:n*4+4]]
        stats=update(model,optim,gs); mixed_count+=stats['mixed']; seen+=4
        if (n+1)%4==0:
            save_checkpoint(model,optim,n+1,mixed_count,seen,prior+time.perf_counter()-start)
            write_json(OUT/'training_progress.json',{'updates':n+1,'planned_updates':updates,'mixed_groups':mixed_count,'groups':seen,
              'zero_reward_gradient_groups':seen-mixed_count,'training_seconds':prior+time.perf_counter()-start})
            record_status(state='training',updates=n+1,planned_updates=updates)
    write_json(OUT/'lineage.json',{'starting_adapter_sha256':ADAPTER_HASH,'final_checkpoint':f'step-{updates:04d}',
       'final_adapter_sha256':adapter_hash(OUT/'checkpoints'/f'step-{updates:04d}'/'adapter'),'updates':updates,
       'mixed_groups':mixed_count,'groups':seen,'mixed_fraction':mixed_count/seen if seen else None})
    model.eval(); record_status(state='trained_evaluation'); evaluate(tok,model,val,rows,'trained')
    metrics=summarize(val,rows,'complete'); metrics['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated(); metrics['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved()
    metrics['mixed_reward_groups']=mixed_count; metrics['groups']=seen; metrics['mixed_reward_fraction']=mixed_count/seen if seen else None
    write_json(OUT/'metrics.json',metrics)
    result=f"# GRPO reasoning pilot\n\nMatched validation: starting {metrics['starting']['paired_correct']}/{len(val)}; trained {metrics['trained']['paired_correct']}/{len(val)}. Fixed {metrics['fixed']}, broken {metrics['broken']}. Mixed-reward groups {mixed_count}/{seen}. See config.json, budget.json, lineage.json and metrics.json.\n\nThe baseline and trained model use the same greedy reasoning prompt and extractor. This is separate from the Candidate B tool-first pipeline. KL coefficient was zero to avoid a separate reference model in this bounded pilot.\n\nReproduce with `python experiments/grpo_reasoning_v1/pilot.py worker` in the frozen environment and scheduled GPU window; see the notebook.\n"
    (OUT/'RESULT.md').write_text(result,encoding='utf-8'); record_status(state='complete',gpu_worker_stopped=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['prepare','worker','summarize']); a=ap.parse_args()
    os.chdir(ROOT); os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    if a.mode=='prepare':
        m,_,ids=freeze(); print(json.dumps({'prepared':True,'selected_fit_parents':len(ids),'fit_skills':len(json.loads((OUT/'fit_ids_private.json').read_text(encoding='utf-8'))['skill_counts']),'split':m['_verified_sha256']})); return
    if a.mode=='summarize':
        m,rows,_=freeze(); print(json.dumps(summarize(m['splits']['validation'],rows,'partial'))); return
    # An OS-enforced lock remains held for the worker lifetime, even if a second
    # launcher starts later or its PID file is stale. Windows releases it on exit.
    import msvcrt
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'worker.lock').open('a+b')
    lock.seek(0)
    try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError: raise RuntimeError('another GRPO worker holds the exclusive lock')
    if time.time()>=END:
        partial_result('window expired'); record_status(state='window_expired',gpu_worker_stopped=True); return
    while time.time()<START:
        record_status(state='waiting_for_window',gpu_worker_stopped=True)
        time.sleep(min(60,max(0,START-time.time())))
    while time.time()<END and not gpu_free():
        record_status(state='waiting_for_gpu',gpu_worker_stopped=True)
        time.sleep(min(60,max(0,END-time.time())))
    if time.time()>=END:
        partial_result('window expired'); record_status(state='window_expired',gpu_worker_stopped=True); return
    threading.Thread(target=enforce_deadline,daemon=True).start()
    try: work()
    except Exception as exc:
        record_status(state='failed',gpu_worker_stopped=True,error_type=type(exc).__name__,message=str(exc))
        (OUT/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        try: partial_result('failed')
        except Exception: pass
        raise


if __name__=='__main__': main()
