"""Resumable single-checkpoint evaluation; validation requires a locked policy."""
import argparse,hashlib,json,os,time
from pathlib import Path
from .data import load_train
from .matrix import CAPS,MODELS,read_split,score
from .paired import PROMPTS,interpret,write_json,result_path,load_result

def adapter_hash(path):
    h=hashlib.sha256()
    for p in sorted(Path(path).glob('*')):
        if p.is_file(): h.update(p.name.encode()); h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()

def dependencies_hash():
    h=hashlib.sha256()
    for name in ('campaign_eval.py','paired.py','expression.py','answers.py','matrix.py'):
        h.update(name.encode()); h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--adapter',required=True); p.add_argument('--partition',choices=['inner_dev','validation'],required=True); p.add_argument('--modes',nargs='+',choices=['reasoning','tool'],required=True); p.add_argument('--output',required=True); p.add_argument('--lock'); args=p.parse_args()
    if len(args.modes)!=len(set(args.modes)): raise ValueError('duplicate modes')
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,transformers,peft,bitsandbytes
    from transformers import AutoTokenizer,AutoModelForImageTextToText,BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    m=read_split(args.manifest); identhash=adapter_hash(args.adapter); modelid,revision=MODELS['gemma']
    metadata=json.loads((Path(args.adapter)/'adapter_config.json').read_text(encoding='utf-8'))
    if metadata['base_model_name_or_path']!=modelid: raise ValueError('adapter base mismatch')
    if args.partition=='validation':
        if not args.lock: raise ValueError('validation lock required')
        lock=json.loads(Path(args.lock).read_text(encoding='utf-8'))
        if lock['split_hash']!=m['_verified_sha256'] or lock['adapter_sha256']!=identhash or lock['modes']!=args.modes or lock['dependencies_sha256']!=dependencies_hash() or lock['policy'] not in ('reasoning','tool_first'): raise ValueError('validation lock mismatch')
    out=Path(args.output); source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); prompt_sha=hashlib.sha256(json.dumps(PROMPTS,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    config={'model':modelid,'revision':revision,'adapter_sha256':identhash,'split_hash':m['_verified_sha256'],'partition':args.partition,'modes':args.modes,'caps':{k:CAPS[k] for k in args.modes},'prompt_sha256':prompt_sha,'source_sha256':source,'precision':'NF4 BF16','decode':'greedy','torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'bitsandbytes':bitsandbytes.__version__}
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=config: raise ValueError('resume configuration mismatch')
    if not cp.exists(): write_json(cp,config)
    if (out/'metrics.json').exists(): print(json.dumps({'already_complete':True}),flush=True); return
    ids=m['splits'][args.partition]; rows=load_train('data/train.csv'); lookup={r['id']:r for r in rows}; tok=AutoTokenizer.from_pretrained(modelid,revision=revision,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(modelid,revision=revision,local_files_only=True,device_map='auto',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),dtype=torch.bfloat16)
    model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False); model.eval(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    for j,ident in enumerate(ids):
        for mode in args.modes:
            if load_result(out,mode,ident) is not None: continue
            q=PROMPTS[mode].format(statement=lookup[ident]['statement']); messages=[{'role':'user','content':q}]
            if mode=='tool': messages.append({'role':'assistant','content':'{'})
            x=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=mode!='tool',continue_final_message=mode=='tool',return_dict=True,return_tensors='pt').to(model.device)
            torch.cuda.synchronize(); before=time.perf_counter()
            with torch.inference_mode(): y=model.generate(**x,max_new_tokens=CAPS[mode],do_sample=False,return_dict_in_generate=True,output_scores=True)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-before; tokens=y.sequences[0,x['input_ids'].shape[1]:]
            eos=model.generation_config.eos_token_id; eos=eos if isinstance(eos,list) else [eos]
            truncated=len(tokens)>=CAPS[mode] and int(tokens[-1]) not in eos
            nonfinite=any(not torch.isfinite(z).all().item() for z in y.scores)
            text=('{' if mode=='tool' else '')+tok.decode(tokens,skip_special_tokens=True)
            r=interpret(mode,text,truncated,nonfinite); r.update(id=ident,mode=mode,generation_seconds=elapsed,generated_tokens=len(tokens)); write_json(result_path(out,mode,ident),r)
        if (j+1)%25==0 or j+1==len(ids): print(json.dumps({'completed_ids':j+1,'total':len(ids)}),flush=True)
    records={mode:{i:load_result(out,mode,i) for i in ids} for mode in args.modes}
    if any(v is None for records_mode in records.values() for v in records_mode.values()): raise ValueError('unfinished records')
    buckets=m['wording_overlap']['buckets_by_id'] if args.partition=='validation' else None
    metrics=score(records,ids,rows,buckets); metrics['run']={'seconds':time.perf_counter()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated()}
    if set(args.modes)=={'reasoning','tool'}:
        from .answers import canonical
        oracle=0
        for i in ids:
            gold=canonical(lookup[i]['answer']); oracle+=int(any(records[k][i]['status']=='ok' and records[k][i].get('answer')==gold for k in args.modes))
        metrics['paired']['candidate_oracle_correct']=oracle
    write_json(out/'metrics.json',metrics)
    print(json.dumps({'totals':{k:metrics[k]['totals'] for k in args.modes},'paired':metrics.get('paired'),'run':metrics['run']}),flush=True)

if __name__=='__main__': main()
