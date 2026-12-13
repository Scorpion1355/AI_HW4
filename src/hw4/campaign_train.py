"""Fit-only reasoning or verified-expression SFT with resumable checkpoints."""
import argparse, hashlib, json, math, os, random, re, time
from pathlib import Path
from .answers import canonical
from .data import load_train
from .matrix import DIRECT, MODELS, read_split
from .paired import PROMPTS, write_json

def supplied_target(row):
    try: steps=json.loads(row['steps'])
    except (ValueError,TypeError): steps=[]
    if isinstance(steps,list) and steps and all(isinstance(x,str) and x.strip() and not re.search(r'(?i)відповідь\s*:',x) for x in steps):
        return PROMPTS['reasoning'].format(statement=row['statement']), '\n'.join(steps)+'\nВідповідь: '+canonical(row['answer']), 'supplied_steps'
    return DIRECT.format(statement=row['statement']),canonical(row['answer']),'answer_only'

def encode(tokenizer, question, target, maximum=768):
    prefix=tokenizer.apply_chat_template([{'role':'user','content':question}],tokenize=True,add_generation_prompt=True)
    completion=tokenizer.encode(target,add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(completion)<2 or len(prefix)+len(completion)>maximum: raise ValueError('empty or overlength target')
    return {'input_ids':prefix+completion,'labels':[-100]*len(prefix)+completion}

def select_program_parents(rows, verified):
    # Favor uncovered answer-only parents, retaining approximately equal
    # supplied-steps and teacher-expression modes, one target per parent.
    steps={r['id'] for r in rows if supplied_target(r)[2]=='supplied_steps'}
    order=lambda ident:hashlib.sha256(('mix20261202'+ident).encode()).hexdigest()
    others=sorted(set(verified)-steps,key=order); overlap=sorted(set(verified)&steps,key=order)
    selected=set(others[:len(steps)])
    remaining_steps=len(steps)
    for ident in overlap:
        if len(selected)+1 > remaining_steps-1: break
        selected.add(ident); remaining_steps-=1
    return selected

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); p.add_argument('--supervision',choices=['original','distilled'],required=True); p.add_argument('--teacher'); p.add_argument('--smoke',action='store_true'); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,transformers,peft,bitsandbytes
    from transformers import AutoTokenizer,AutoModelForImageTextToText,BitsAndBytesConfig,get_cosine_schedule_with_warmup
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    torch.manual_seed(20261202); random.seed(20261202)
    manifest=read_split(args.manifest); fit=set(manifest['splits']['fit']); rows=[r for r in load_train('data/train.csv') if r['id'] in fit]
    if len(rows)!=1102: raise ValueError('unexpected fit size')
    rows.sort(key=lambda r:r['id']); random.Random(20261202).shuffle(rows)
    teacher={}
    teacher_digest=None
    if args.supervision=='distilled':
        if not args.teacher: raise ValueError('verified teacher data required')
        source=Path(args.teacher); teacher_digest=hashlib.sha256(source.read_bytes()).hexdigest()
        data=json.loads(source.read_text(encoding='utf-8'))
        if data['split_hash']!=manifest['_verified_sha256']: raise ValueError('teacher split mismatch')
        for record in data['records']:
            if record['id'] not in fit or record['id'] in teacher or record['status']!='verified': raise ValueError('invalid teacher provenance')
            teacher[record['id']]=record['payload']
        if not teacher: raise ValueError('no verified teacher records')
    elif args.teacher: raise ValueError('unexpected teacher data')
    out=Path(args.output); modelid,revision=MODELS['gemma']
    config={'split_hash':manifest['_verified_sha256'],'model':modelid,'revision':revision,'supervision':args.supervision,'teacher_sha256':teacher_digest,'seed':20261202,'rank':16,'alpha':32,'dropout':.05,'lr':1e-4,'weight_decay':.01,'warmup':.05,'batch':1,'accumulation':16,'max_length':768,'epochs':1,'precision':'NF4 BF16','smoke':args.smoke,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'bitsandbytes':bitsandbytes.__version__}
    config_file=out/'config.json'
    if out.exists() and not args.resume: raise ValueError('run exists; use resume or a new output')
    if args.resume:
        if not config_file.exists() or json.loads(config_file.read_text(encoding='utf-8'))!=config: raise ValueError('resume configuration mismatch')
    else: out.mkdir(parents=True); write_json(config_file,config)
    selected_teacher=select_program_parents(rows,teacher) if teacher else set()
    tok=AutoTokenizer.from_pretrained(modelid,revision=revision,local_files_only=True)
    items=[]; modes={}; counts={'supplied_steps':0,'answer_only':0,'verified_expression':0}; fallbacks=0
    for row in rows:
        q,target,mode=supplied_target(row)
        if row['id'] in selected_teacher:
            q=PROMPTS['tool'].format(statement=row['statement']); target=json.dumps(teacher[row['id']],ensure_ascii=False,separators=(',',':')); mode='verified_expression'
        try: item=encode(tok,q,target)
        except ValueError:
            if mode!='supplied_steps': raise ValueError('nonempty target exceeds 768 tokens') from None
            q,target,mode=DIRECT.format(statement=row['statement']),canonical(row['answer']),'answer_only'; item=encode(tok,q,target); fallbacks+=1
        counts[mode]+=1; modes[row['id']]=mode; items.append(item)
    if args.smoke:
        chosen=[]
        for wanted in ('supplied_steps','answer_only'):
            matches=[item for row,item in zip(rows,items) if modes[row['id']]==wanted]
            if matches: chosen.append(matches[0])
        if not chosen: raise ValueError('no smoke targets')
        items=chosen
    data_info={'fit_parents':len(rows),'mode_counts':counts,'verified_teacher_parents':len(teacher),'selected_teacher_parents':len(selected_teacher),'mix_rule':'prefer verified parents without supplied steps, then balance teacher programs with retained supplied steps; deterministic parent order','steps_too_long_fallbacks':fallbacks,'training_tokens':sum(len(x['input_ids']) for x in items),'completion_tokens':sum(sum(t!=-100 for t in x['labels']) for x in items),'max_length':max(len(x['input_ids']) for x in items)}
    write_json(out/'data_summary.json',data_info); print(json.dumps(data_info),flush=True)
    model=AutoModelForImageTextToText.from_pretrained(modelid,revision=revision,local_files_only=True,device_map='auto',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),dtype=torch.bfloat16)
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    targets=[n for n,_ in model.named_modules() if 'language_model.layers.' in n and n.rsplit('.',1)[-1] in {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}]
    if not targets: raise ValueError('decoder targets missing')
    checkpoints=sorted((out/'checkpoints').glob('step-*')) if (out/'checkpoints').exists() else []
    checkpoints=[q for q in checkpoints if (q/'complete.json').exists()]
    latest=checkpoints[-1] if checkpoints else None
    if latest: model=PeftModel.from_pretrained(model,latest/'adapter',is_trainable=True)
    else: model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,bias='none'))
    trainable=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
    if not trainable or any('lora_' not in n or 'language_model.layers.' not in n or any(x in n for x in ('vision_tower','multi_modal_projector','embed_tokens','lm_head')) for n,_ in trainable): raise ValueError('unexpected trainable module')
    optim=torch.optim.AdamW((v for _,v in trainable),lr=1e-4,weight_decay=.01); updates=math.ceil(len(items)/16)
    scheduler=get_cosine_schedule_with_warmup(optim,num_warmup_steps=0 if args.smoke else math.ceil(updates*.05),num_training_steps=updates)
    begin=0; done=0; prior_seconds=0.0
    if latest:
        state=torch.load(latest/'state.pt',map_location='cpu',weights_only=False)
        optim.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']); torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng']); begin=state['next_row']; done=state['updates']; prior_seconds=state['seconds']
    if begin>=len(items): print(json.dumps({'already_complete':True,'updates':done}),flush=True); return
    before=[v.detach().clone() for _,v in trainable] if args.smoke else None
    model.train(); optim.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); last_loss=None
    for i in range(begin,len(items)):
        item=items[i]; x=torch.tensor([item['input_ids']],device=model.device); y=torch.tensor([item['labels']],device=model.device)
        if not y.ne(-100).any() or y[0,-1].item()!=tok.eos_token_id: raise ValueError('loss mask invalid')
        output=model(input_ids=x,attention_mask=torch.ones_like(x),labels=y); loss=output.loss
        if not torch.isfinite(loss).item() or not torch.isfinite(output.logits).all().item(): raise RuntimeError('nonfinite loss or logits')
        (loss/min(16,len(items)-(i//16)*16)).backward(); last_loss=float(loss.detach().cpu())
        if (i+1)%16==0 or i+1==len(items):
            grads=[v.grad for _,v in trainable if v.grad is not None]
            if not grads or any(not torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads): raise RuntimeError('invalid gradients')
            torch.nn.utils.clip_grad_norm_((v for _,v in trainable),1.0,error_if_nonfinite=True); optim.step(); scheduler.step(); optim.zero_grad(set_to_none=True); done+=1
            if done%8==0 or done==math.ceil(updates/2) or i+1==len(items):
                cp=out/'checkpoints'/f'step-{done:04d}'; cp.mkdir(parents=True,exist_ok=True)
                model.save_pretrained(cp/'adapter',safe_serialization=True)
                torch.save({'optimizer':optim.state_dict(),'scheduler':scheduler.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'next_row':i+1,'updates':done,'seconds':prior_seconds+time.perf_counter()-start},cp/'state.pt')
                write_json(cp/'complete.json',{'rows':i+1,'updates':done})
                write_json(out/'progress.json',{'rows':i+1,'total':len(items),'updates':done,'seconds':prior_seconds+time.perf_counter()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'last_loss':last_loss})
                print(json.dumps({'rows':i+1,'total':len(items),'updates':done}),flush=True)
    if args.smoke and not any(not torch.equal(old,v.detach()) for old,(_,v) in zip(before,trainable)): raise RuntimeError('smoke weights unchanged')
    write_json(out/'complete.json',{'rows':len(items),'updates':done,'seconds':prior_seconds+time.perf_counter()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'finite':True,'smoke_weights_changed':True if args.smoke else None,'last_loss':last_loss})

if __name__=='__main__': main()
