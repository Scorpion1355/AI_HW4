"""Private resumable prompting benchmark on the frozen v2 split."""
import argparse, hashlib, json, os, platform, time
from collections import Counter, defaultdict
from pathlib import Path
from .answers import canonical
from .data import load_train
from .paired import PROMPTS, interpret, read_manifest, write_json, result_path, load_result
from .split import digest

SPLIT='cfd87e2b33a6011ef361cc4b900294e0ca5b52e64c7030d19fb6373e0eabaa15'
MODELS={'gemma':('google/gemma-3-4b-it','093f9f388b31de276ce2de164bdc2081324b9767'),
        'mamay':('INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0','d412311be458242624cf1206c0679fa2fd0defdb')}
DIRECT='Розв’яжи задачу. Виведи лише числову відповідь без пояснень.\n\nЗадача:\n{statement}'
CAPS={'direct':32,'reasoning':160,'fewshot':160,'tool':96}

def read_split(path):
    m=read_manifest(path)
    if m['_verified_sha256']!=SPLIT or {k:len(v) for k,v in m['splits'].items()}!={'fit':1102,'inner_dev':118,'validation':306}: raise ValueError('unexpected split')
    return m

def demonstrations(rows, fit):
    # Fixed lexical ID order; supplied step lists and canonical answers only.
    ids=set(fit); candidates=[]
    for row in rows:
        if row['id'] not in ids: continue
        try: steps=json.loads(row['steps']); canonical(row['answer'])
        except (ValueError,TypeError): continue
        if isinstance(steps,list) and steps and all(isinstance(x,str) and x.strip() for x in steps): candidates.append(row)
    candidates.sort(key=lambda x:x['id'])
    if len(candidates)<2: raise ValueError('not enough fit demonstrations')
    return candidates[:2]

def prompt(mode, row, demos):
    if mode=='direct': return DIRECT.format(statement=row['statement'])
    if mode in ('reasoning','tool'): return PROMPTS[mode].format(statement=row['statement'])
    examples=[]
    for d in demos:
        examples.append(PROMPTS['reasoning'].format(statement=d['statement'])+'\n'+ '\n'.join(json.loads(d['steps']))+'\nВідповідь: '+canonical(d['answer']))
    return '\n\n'.join(examples)+'\n\n'+PROMPTS['reasoning'].format(statement=row['statement'])

def parse(mode,text,truncated,nonfinite):
    if mode=='direct':
        result={'status':'invalid','truncated':truncated,'nonfinite':nonfinite,'executor_seconds':0.0}
        if nonfinite: result['failure']='nonfinite_scores'; return result
        try: result.update(status='ok',answer=canonical(text))
        except ValueError: result['failure']='invalid_scalar'
        return result
    return interpret('reasoning' if mode=='fewshot' else mode,text,truncated,nonfinite)

def score(records,ids,rows,buckets=None):
    byid={r['id']:r for r in rows}; out={}
    for mode,vals in records.items():
        total=Counter(); skill=defaultdict(Counter); overlap=defaultdict(Counter)
        for ident in ids:
            r=vals[ident]; correct=r['status']=='ok' and r['answer']==canonical(byid[ident]['answer'])
            total['n']+=1; total['correct']+=int(correct); total['invalid']+=int(r['status']!='ok'); total['truncated']+=int(r['truncated']); total['generation_seconds']+=r['generation_seconds']; total['executor_seconds']+=r['executor_seconds']
            if r['status']!='ok': total[r['failure']]+=1
            s=skill[byid[ident]['skill']]; s['n']+=1; s['correct']+=int(correct)
            if buckets is not None: b=overlap[buckets[ident]]; b['n']+=1; b['correct']+=int(correct)
        out[mode]={'totals':dict(total),'skills':dict(skill),'wording_overlap':dict(overlap)}
    if 'reasoning' in records and 'tool' in records:
        cross=Counter(); policy=Counter()
        for ident in ids:
            a,b=records['reasoning'][ident],records['tool'][ident]; gold=canonical(byid[ident]['answer'])
            ac=a['status']=='ok' and a['answer']==gold; bc=b['status']=='ok' and b['answer']==gold
            cross['both_correct' if ac and bc else 'reasoning_only' if ac else 'tool_only' if bc else 'both_wrong']+=1
            chosen=b if b['status']=='ok' else a
            policy['correct']+=int(chosen['status']=='ok' and chosen.get('answer')==gold); policy['n']+=1
        out['paired']={'disagreement':dict(cross),'tool_first':dict(policy)}
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--model',required=True,choices=MODELS); ap.add_argument('--phase',required=True,choices=['smoke','inner_dev','validation']); ap.add_argument('--modes',nargs='+',choices=CAPS,required=True); ap.add_argument('--output',required=True); ap.add_argument('--freeze'); ap.add_argument('--selection'); ap.add_argument('--adapter'); args=ap.parse_args()
    if len(set(args.modes))!=len(args.modes): raise ValueError('duplicate mode')
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,transformers,bitsandbytes
    from transformers import AutoProcessor, AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    manifest=read_split(args.manifest); rows=load_train('data/train.csv'); byid={r['id']:r for r in rows}; demos=demonstrations(rows,manifest['splits']['fit'])
    ids=manifest['splits']['fit'][:4] if args.phase=='smoke' else manifest['splits'][args.phase]
    modelid,revision=MODELS[args.model]; modelpath=modelid if args.model=='gemma' else 'artifacts/mamay-model'
    out=Path(args.output); prompt_hash=hashlib.sha256(json.dumps({'direct':DIRECT,'reasoning':PROMPTS['reasoning'],'fewshot':'supplied-fit-steps-v1','tool':PROMPTS['tool']},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.phase=='validation':
        if not args.freeze or not args.selection: raise ValueError('benchmark freeze and prior base selection required')
        frozen=json.loads(Path(args.freeze).read_text(encoding='utf-8')); checksum=frozen.pop('sha256')
        if digest(frozen)!=checksum or frozen['split_sha256']!=SPLIT or frozen['matrix_source_sha256']!=source or frozen['prompt_sha256']!=prompt_hash or frozen['demonstration_ids']!=[d['id'] for d in demos]: raise ValueError('benchmark freeze mismatch')
        choice=json.loads(Path(args.selection).read_text(encoding='utf-8'))
        if choice.get('split_hash')!=SPLIT or choice.get('base') not in MODELS: raise ValueError('invalid prior base selection')
    adapter_hash=None
    if args.adapter:
        if args.modes!=['direct']: raise ValueError('adapter comparison requires direct mode only')
        adapter_path=Path(args.adapter); metadata=json.loads((adapter_path/'adapter_config.json').read_text(encoding='utf-8'))
        if metadata['base_model_name_or_path'] not in (modelid,modelpath): raise ValueError('adapter base mismatch')
        h=hashlib.sha256()
        for file in sorted(adapter_path.glob('*')):
            if file.is_file(): h.update(file.name.encode()); h.update(hashlib.sha256(file.read_bytes()).digest())
        adapter_hash=h.hexdigest()
    config={'phase':args.phase,'model':modelid,'revision':revision,'adapter_sha256':adapter_hash,'split_hash':SPLIT,'modes':args.modes,'caps':CAPS,'prompt_hash':prompt_hash,'source_sha256':source,'demonstration_ids':[d['id'] for d in demos],'demonstration_rule':'first two sorted fit IDs with nonempty string-list supplied steps and canonical answer','decoding':'greedy','precision':'NF4 BF16','seed':20261202,'torch':torch.__version__,'transformers':transformers.__version__,'bitsandbytes':bitsandbytes.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),'tool_assistant_prefix':'{'}
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=config: raise ValueError('frozen configuration mismatch')
    if not cp.exists(): write_json(cp,config)
    processor=None if args.model=='gemma' else AutoProcessor.from_pretrained(modelpath,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(modelpath,revision=revision,local_files_only=True) if processor is None else processor.tokenizer
    if not tok.chat_template: raise ValueError('official tokenizer chat template missing')
    model=AutoModelForImageTextToText.from_pretrained(modelpath,revision=revision if args.model=='gemma' else None,local_files_only=True,device_map='auto',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False)
    model.eval(); torch.cuda.reset_peak_memory_stats(); wall=time.perf_counter()
    for index,ident in enumerate(ids):
        for mode in args.modes:
            if load_result(out,mode,ident) is not None: continue
            messages=[{'role':'user','content':prompt(mode,byid[ident],demos)}]
            if mode=='tool': messages.append({'role':'assistant','content':'{'})
            inputs=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=mode!='tool',continue_final_message=mode=='tool',return_dict=True,return_tensors='pt').to(model.device)
            torch.cuda.synchronize(); start=time.perf_counter()
            with torch.inference_mode(): output=model.generate(**inputs,max_new_tokens=CAPS[mode],do_sample=False,return_dict_in_generate=True,output_scores=True)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            tokens=output.sequences[0,inputs['input_ids'].shape[1]:]; eos=model.generation_config.eos_token_id; eos=eos if isinstance(eos,list) else [eos]
            truncated=len(tokens)>=CAPS[mode] and int(tokens[-1]) not in eos
            finite=not any(not torch.isfinite(x).all().item() for x in output.scores)
            text=('{' if mode=='tool' else '')+tok.decode(tokens,skip_special_tokens=True)
            r=parse(mode,text,truncated,not finite); r.update(id=ident,mode=mode,generation_seconds=elapsed,generated_tokens=len(tokens))
            write_json(result_path(out,mode,ident),r)
        if (index+1)%25==0 or index+1==len(ids): print(json.dumps({'phase':args.phase,'completed_ids':index+1,'total':len(ids)}),flush=True)
    records={mode:{i:load_result(out,mode,i) for i in ids} for mode in args.modes}
    if any(v is None for rs in records.values() for v in rs.values()): raise ValueError('unfinished jobs')
    buckets=manifest['wording_overlap']['buckets_by_id'] if args.phase=='validation' else None
    metrics=score(records,ids,rows,buckets); metrics['run']={'wall_seconds':time.perf_counter()-wall,'peak_vram_bytes':torch.cuda.max_memory_allocated()}
    write_json(out/'metrics.json',metrics)
    print(json.dumps({'phase':args.phase,'totals':{m:metrics[m]['totals'] for m in args.modes},'run':metrics['run']}),flush=True)

if __name__=='__main__': main()
