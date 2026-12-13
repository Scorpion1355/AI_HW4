"""Frozen, resumable paired inner-dev experiment. Never reads test.csv."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .answers import canonical, extract
from .expression import execute
from .split import digest

MODEL = 'google/gemma-3-4b-it'
REVISION = '093f9f388b31de276ce2de164bdc2081324b9767'
SPLIT_HASH = 'f79013b84d13d58f3e6185c621e07c42af450064c9bf8f9316bf7ae0be857ff6'
PROMPTS = {
    'reasoning': 'Розв’яжи задачу стисло українською. Останній рядок має бути точно у форматі: Відповідь: <число>.\n\nЗадача:\n{statement}',
    'tool': ('Розв’яжи задачу, склавши арифметичний вираз. Поверни лише один JSON-об’єкт з двома рядковими полями: '
             '"representation" і "expression" (вираз). Значення representation має бути точно одним англійським словом '
             '"integer", "decimal" або "fraction" без перекладу та додаткових символів. '
             'Перший символ відповіді — {{, останній — }}. '
             'Не використовуй блок коду, зворотні апострофи, markdown чи пояснення. '
             'Обери форму відповіді відповідно до задачі. Доступні цілі та десяткові числа з крапкою, дужки, унарні + і -, '
             'операції +, -, *, /, //, %, **; // і % лише для цілих, ділення округлюється вниз. '
             'Функції abs(x), min(a,b,...), max(a,b,...), gcd(a,b,...), lcm(a,b,...). '
             'Для округлення використай round(x, places, mode), де places — ціле від 0 до 12, '
             'а mode — одне з імен без лапок: half_even, half_up, floor, ceiling, toward_zero. '
             'Вираз використовує точну арифметику; нескінченний десятковий дріб потребує явного round. '
             'Степінь має бути цілим від -32 до 32.\n\nЗадача:\n{statement}')
}
CAPS = {'reasoning': 160, 'tool': 96}


def strict_tool(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('duplicate')
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    except (ValueError, TypeError, RecursionError):
        return None, 'invalid_json'
    if (type(value) is not dict or set(value) != {'representation', 'expression'} or
            type(value['representation']) is not str or value['representation'] not in {'integer','decimal','fraction'} or
            type(value['expression']) is not str):
        return None, 'schema_rejection'
    return value, None


def interpret(mode, text, truncated=False, nonfinite=False):
    result = {'status': 'invalid', 'truncated': truncated, 'nonfinite': nonfinite, 'executor_seconds': 0.0}
    if nonfinite:
        result['failure'] = 'nonfinite_scores'; return result
    if mode == 'reasoning':
        try: result.update(status='ok', answer=extract(text))
        except ValueError: result['failure'] = 'invalid_final_answer'
        return result
    payload, failure = strict_tool(text)
    if failure:
        result['failure'] = failure; return result
    start = time.perf_counter()
    output = execute(payload)
    result['executor_seconds'] = time.perf_counter() - start
    if 'answer' in output: result.update(status='ok', answer=output['answer'])
    else: result.update(failure='execution_failure', execution_error=output['error'])
    return result


def source_hash():
    h=hashlib.sha256()
    for name in ('paired.py','expression.py','answers.py'):
        h.update(name.encode()); h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def read_manifest(path):
    manifest=json.loads(Path(path).read_text(encoding='utf-8'))
    expected=manifest.pop('sha256')
    if digest(manifest) != expected: raise ValueError('modified split manifest')
    manifest['_verified_sha256']=expected
    return manifest


def select_rows(train, ids, *, scoring=False):
    wanted=set(ids); selected={}
    with open(train, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            ident=row['id']
            if ident in wanted:
                if ident in selected: raise ValueError('duplicate selected ID')
                selected[ident] = ({'answer':row['answer'],'skill':row['skill']} if scoring else {'statement':row['statement']})
    if set(selected)!=wanted: raise ValueError('selected IDs missing')
    return selected


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def result_path(out, mode, ident):
    return out / 'records' / mode / (hashlib.sha256(ident.encode()).hexdigest()+'.json')


def load_result(out, mode, ident):
    path=result_path(out,mode,ident)
    if not path.exists(): return None
    result=json.loads(path.read_text(encoding='utf-8'))
    if result.get('id') != ident or result.get('mode') != mode: raise ValueError('corrupt result identity')
    return result


def score(out, ids, labels, overlap_buckets=None):
    totals=Counter(); skills=defaultdict(Counter); failures={m:Counter() for m in CAPS}; durations=Counter(); paired=0
    bucket_counts=defaultdict(Counter)
    for ident in ids:
        results={mode:load_result(out,mode,ident) for mode in CAPS}
        if not all(results.values()): continue
        paired+=1; gold=canonical(labels[ident]['answer']); skill=labels[ident]['skill']; skills[skill]['n']+=1
        correct={}
        for mode, result in results.items():
            ok=result['status']=='ok' and result['answer']==gold
            correct[mode]=ok; totals[mode+'_correct']+=int(ok); skills[skill][mode]+=int(ok)
            if overlap_buckets is not None:
                bucket=overlap_buckets[ident]; bucket_counts[bucket]['n']+=int(mode=='reasoning'); bucket_counts[bucket][mode]+=int(ok)
            failures[mode]['invalid']+=int(result['status']!='ok')
            failures[mode]['truncated']+=int(result['truncated'])
            failures[mode]['nonfinite']+=int(result['nonfinite'])
            if result['status']!='ok': failures[mode][result['failure']]+=1
            if mode=='tool' and result['status']=='ok': failures[mode]['valid_but_wrong']+=int(not ok)
            durations[mode+'_generation_seconds']+=result['generation_seconds']
            durations[mode+'_executor_seconds']+=result['executor_seconds']
        totals[('both_correct' if correct['reasoning'] and correct['tool'] else 'reasoning_only' if correct['reasoning'] else 'tool_only' if correct['tool'] else 'both_wrong')]+=1
    return {'paired':paired,'counts':dict(totals),'failures':{k:dict(v) for k,v in failures.items()},'durations':dict(durations),'skills':dict(skills),'wording_overlap':dict(bucket_counts)}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--phase',choices=('integration','run'),required=True)
    parser.add_argument('--train',default='data/train.csv'); parser.add_argument('--manifest',required=True); parser.add_argument('--partition',choices=('inner_dev','validation'),default='inner_dev')
    parser.add_argument('--output',default='runs/gemma_paired_inner_v1'); args=parser.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch, transformers, bitsandbytes, accelerate
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    manifest=read_manifest(args.manifest); out=Path(args.output)
    ids=manifest['splits']['fit'][:4] if args.phase=='integration' else manifest['splits'][args.partition]
    prompts_hash=hashlib.sha256(json.dumps(PROMPTS,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    config={'model':MODEL,'revision':REVISION,'split_hash':manifest['_verified_sha256'],'split_version':manifest.get('version','v1'),'partition':args.partition,'prompt_version':'paired-v1','prompt_sha256':prompts_hash,'source_sha256':source_hash(),
            'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'bitsandbytes':bitsandbytes.__version__,'accelerate':accelerate.__version__,
            'gpu':torch.cuda.get_device_name(0),'precision':'NF4 BF16','do_sample':False,'caps':CAPS,'field':'statement','seed':20261202,'phase':args.phase,'tool_assistant_prefix':'{'}
    if args.phase=='run':
        check=out/'integration.json'
        if not check.exists(): raise ValueError('fit integration must pass first')
        integration=json.loads(check.read_text(encoding='utf-8'))
        if not integration['passed'] or integration['source_sha256']!=config['source_sha256'] or integration['prompt_sha256']!=prompts_hash or integration.get('split_sha256')!=config['split_hash']: raise ValueError('integration does not match frozen implementation')
    config_path=out / ('integration_config.json' if args.phase=='integration' else 'config.json')
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config: raise ValueError('experiment configuration changed; use a new experiment ID')
    if args.phase=='integration' and (out/'config.json').exists(): raise ValueError('experiment frozen')
    if not config_path.exists(): write_json(config_path,config)
    rows=select_rows(args.train,ids)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(MODEL,revision=REVISION,local_files_only=True,device_map='auto',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),dtype=torch.bfloat16)
    if model.config._commit_hash!=REVISION: raise ValueError('model revision mismatch')
    model.eval(); torch.cuda.reset_peak_memory_stats()
    target=out/'fit_integration' if args.phase=='integration' else out
    for index,ident in enumerate(ids):
        for mode in CAPS:
            if load_result(target,mode,ident) is not None: continue
            prompt=PROMPTS[mode].format(statement=rows[ident]['statement'])
            messages=[{'role':'user','content':prompt}]
            if mode=='tool':
                messages.append({'role':'assistant','content':'{'})
                inputs=tokenizer.apply_chat_template(messages,tokenize=True,continue_final_message=True,return_dict=True,return_tensors='pt').to(model.device)
            else:
                inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(model.device)
            torch.cuda.synchronize(); start=time.perf_counter()
            with torch.inference_mode(): generated=model.generate(**inputs,max_new_tokens=CAPS[mode],do_sample=False,return_dict_in_generate=True,output_scores=True)
            torch.cuda.synchronize(); generation_seconds=time.perf_counter()-start
            tokens=generated.sequences[0,inputs['input_ids'].shape[1]:]
            truncated=len(tokens)>=CAPS[mode] and int(tokens[-1]) not in (model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id,list) else [model.generation_config.eos_token_id])
            nonfinite=any(not torch.isfinite(scores).all().item() for scores in generated.scores)
            text=('{' if mode=='tool' else '') + tokenizer.decode(tokens,skip_special_tokens=True)
            result=interpret(mode,text,truncated,nonfinite)
            if args.phase=='integration' and mode=='tool':
                stripped=text.strip()
                result['shape']={'empty':not bool(stripped),'starts_brace':stripped.startswith('{'),'ends_brace':stripped.endswith('}'),'starts_fence':stripped.startswith('```'),'has_braces':'{' in stripped and '}' in stripped}
                try:
                    obj=json.loads(stripped)
                    result['shape'].update({'object':type(obj) is dict,'representation_key':type(obj) is dict and 'representation' in obj,'expression_key':type(obj) is dict and 'expression' in obj,'exact_keys':type(obj) is dict and set(obj)=={'representation','expression'},'valid_representation':type(obj) is dict and obj.get('representation') in ('integer','decimal','fraction'),'expression_string':type(obj) is dict and isinstance(obj.get('expression'),str)})
                except (ValueError, TypeError): pass
            result.update(id=ident,mode=mode,generation_seconds=generation_seconds,generated_tokens=len(tokens))
            write_json(result_path(target,mode,ident),result)
        if (index+1)%10==0 or index+1==len(ids): print(json.dumps({'phase':args.phase,'paired_completed':index+1,'total':len(ids)}),flush=True)
    peak=torch.cuda.max_memory_allocated()
    if args.phase=='integration':
        counts={mode:sum(load_result(target,mode,i)['status']=='ok' for i in ids) for mode in CAPS}
        passed=all(counts.values())
        write_json(out/'integration.json',{'passed':passed,'valid_counts':counts,'rows':len(ids),'source_sha256':source_hash(),'prompt_sha256':prompts_hash,'split_sha256':config['split_hash'],'peak_vram_bytes':peak})
        print(json.dumps({'integration_passed':passed,'valid_counts':counts,'rows':len(ids)}),flush=True)
        if not passed: raise SystemExit(2)
    else:
        labels=select_rows(args.train,ids,scoring=True)
        buckets=manifest.get('wording_overlap',{}).get('buckets_by_id') if args.partition=='validation' else None
        if args.partition=='validation' and (buckets is None or set(buckets)!=set(ids)): raise ValueError('validation overlap buckets missing')
        metrics=score(out,ids,labels,buckets); metrics['peak_vram_bytes']=peak
        write_json(out/'metrics.json',metrics)
        print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
