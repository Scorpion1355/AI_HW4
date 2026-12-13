"""Open-teacher expressions on fit IDs only; local execution and gold checks."""
import argparse,ast,hashlib,json,os,random,time
from collections import Counter,defaultdict
from pathlib import Path
from .answers import canonical
from .data import load_train
from .expression import execute
from .matrix import read_split
from .paired import PROMPTS,strict_tool,write_json

def useful_expression(text):
    try: tree=ast.parse(text,mode='eval')
    except (SyntaxError,ValueError,RecursionError): return False
    nodes=list(ast.walk(tree)); numbers=sum(isinstance(n,ast.Constant) and type(n.value) in (int,float) for n in nodes)
    if numbers<2 or not any(isinstance(n,(ast.BinOp,ast.Call)) for n in nodes): return False
    root=tree.body
    if isinstance(root,ast.BinOp) and isinstance(root.left,ast.Constant) and isinstance(root.right,ast.Constant):
        a,b=root.left.value,root.right.value
        if type(a) in (int,float) and type(b) in (int,float):
            if isinstance(root.op,(ast.Add,ast.Sub)) and b==0: return False
            if isinstance(root.op,(ast.Mult,ast.Div)) and b==1: return False
            if isinstance(root.op,ast.Mult) and a==1: return False
    return True

def pilot_ids(rows,fit,seed=20261202):
    groups=defaultdict(list)
    for r in rows:
        if r['id'] in fit:
            fmt='fraction' if '/' in r['answer'] else 'decimal' if '.' in r['answer'] else 'integer'
            groups[(r['skill'],fmt)].append(r['id'])
    rng=random.Random(seed)
    for group in groups.values(): group.sort(); rng.shuffle(group)
    # Skill round robin, with rare formats first inside each skill.
    byskill=defaultdict(list)
    for (skill,fmt),ids in sorted(groups.items(),key=lambda x:(x[0][0],{'integer':0,'decimal':1,'fraction':2}[x[0][1]])):
        byskill[skill].extend(ids)
    result=[]
    while len(result)<min(64,len(fit)):
        changed=False
        for skill in sorted(byskill):
            if byskill[skill] and len(result)<64: result.append(byskill[skill].pop()); changed=True
        if not changed: break
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); p.add_argument('--scope',choices=['pilot','fit'],required=True); args=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,transformers,bitsandbytes
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    m=read_split(args.manifest); fit=set(m['splits']['fit']); rows=load_train('data/train.csv'); byid={r['id']:r for r in rows if r['id'] in fit}
    if len(byid)!=1102: raise ValueError('fit coverage mismatch')
    selected=pilot_ids(rows,fit) if args.scope=='pilot' else sorted(fit)
    if not set(selected)<=fit: raise ValueError('teacher access denied')
    teacher='artifacts/qwen3-4b-teacher'; metadata=Path(teacher)/'.cache/huggingface/download/config.json.metadata'
    if not metadata.exists(): raise ValueError('official teacher revision metadata missing')
    revision=metadata.read_text(encoding='utf-8').splitlines()[0].strip()
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision): raise ValueError('invalid teacher revision')
    out=Path(args.output); config={'model':'Qwen/Qwen3-4B-Instruct-2507','revision':revision,'split_hash':m['_verified_sha256'],'prompt':'typed-expression-v1','seed':20261202,'cap':96,'decode':'greedy','precision':'NF4 BF16','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'transformers':transformers.__version__,'bitsandbytes':bitsandbytes.__version__}
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=config: raise ValueError('teacher resume configuration mismatch')
    if not cp.exists(): write_json(cp,config)
    tok=AutoTokenizer.from_pretrained(teacher,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(teacher,local_files_only=True,device_map='auto',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),dtype=torch.bfloat16)
    model.eval(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    for index,ident in enumerate(selected):
        path=out/'records'/(hashlib.sha256(ident.encode()).hexdigest()+'.json')
        if path.exists():
            old=json.loads(path.read_text(encoding='utf-8'))
            if old.get('id')!=ident: raise ValueError('teacher record identity mismatch')
            continue
        processing_start=time.perf_counter(); row=byid[ident]; q=PROMPTS['tool'].format(statement=row['statement'])
        messages=[{'role':'user','content':q},{'role':'assistant','content':'{'}]
        x=tok.apply_chat_template(messages,tokenize=True,continue_final_message=True,return_dict=True,return_tensors='pt').to(model.device)
        torch.cuda.synchronize(); before=time.perf_counter()
        with torch.inference_mode(): y=model.generate(**x,max_new_tokens=96,do_sample=False,return_dict_in_generate=True,output_scores=True)
        torch.cuda.synchronize(); generation_seconds=time.perf_counter()-before
        tokens=y.sequences[0,x['input_ids'].shape[1]:]; eos=model.generation_config.eos_token_id; eos=eos if isinstance(eos,list) else [eos]
        truncated=len(tokens)>=96 and int(tokens[-1]) not in eos
        finite=all(torch.isfinite(z).all().item() for z in y.scores)
        text='{'+tok.decode(tokens,skip_special_tokens=True); payload,failure=strict_tool(text)
        result={'id':ident,'generation_seconds':generation_seconds,'truncated':truncated,'status':'rejected'}
        if not finite: result['reason']='nonfinite'
        elif truncated: result['reason']='truncated'
        elif failure: result['reason']=failure
        elif not useful_expression(payload['expression']): result['reason']='constant_or_invalid'
        else:
            computed=execute(payload)
            if 'error' in computed: result['reason']='execution_failure'
            elif computed['answer']!=canonical(row['answer']): result['reason']='gold_disagreement'
            else: result.update(status='verified',payload=payload)
        result['processing_seconds']=time.perf_counter()-processing_start
        write_json(path,result)
        if (index+1)%16==0 or index+1==len(selected): print(json.dumps({'scope':args.scope,'completed':index+1,'total':len(selected)}),flush=True)
    records=[]; totals=Counter(); total_gen=0; total_processing=0
    for ident in selected:
        path=out/'records'/(hashlib.sha256(ident.encode()).hexdigest()+'.json'); r=json.loads(path.read_text(encoding='utf-8'))
        if r['id']!=ident: raise ValueError('teacher record identity mismatch')
        totals[r.get('reason','verified')]+=1; total_gen+=r['generation_seconds']; total_processing+=r['processing_seconds']
        if r['status']=='verified': records.append({'id':ident,'status':'verified','payload':r['payload']})
    result={'model':config['model'],'revision':revision,'split_hash':config['split_hash'],'scope':args.scope,'records':records,'counts':dict(totals),'parents':len(selected),'generation_seconds':total_gen,'processing_seconds':total_processing}
    write_json(out/(args.scope+'_verified.json'),result)
    strata=defaultdict(list)
    for record in records: strata[(byid[record['id']]['skill'],record['payload']['representation'])].append(record)
    for k in strata: strata[k].sort(key=lambda x:hashlib.sha256(('audit20261202'+x['id']).encode()).hexdigest())
    audit=[]
    while len(audit)<min(32,len(records)):
        for key in sorted(strata):
            if strata[key] and len(audit)<32: audit.append(strata[key].pop())
    write_json(out/(args.scope+'_audit_private.json'),{'records':audit,'note':'Student audit: numeric agreement does not prove expression matches the problem.'})
    seconds=time.perf_counter()-start
    print(json.dumps({'scope':args.scope,'counts':dict(totals),'parents':len(selected),'generation_seconds':total_gen,'processing_seconds':total_processing,'current_process_seconds':seconds,'verified_per_gpu_hour':len(records)*3600/total_processing if total_processing else 0,'peak_vram_bytes':torch.cuda.max_memory_allocated()}),flush=True)

if __name__=='__main__': main()
