"""Deterministic normalized-duplicate holdout; no model outputs are used."""
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from .split import digest, validate

SEED = 20261202

def normalized(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())

def answer_format(row):
    value=row['answer']
    return 'fraction' if '/' in value else 'decimal' if '.' in value or ',' in value else 'integer_or_other'

def exposed_fit_ids(runs):
    ids=set()
    for path in sorted(Path(runs).glob('*/fit_integration/records/*/*.json')):
        with path.open(encoding='utf-8') as f: ids.add(json.load(f)['id'])
    return ids

def groups_for(rows):
    groups=defaultdict(list)
    for row in rows: groups[normalized(row['statement'])].append(row)
    return list(groups.values())

def build(rows, old_inner, exposed_fit, seed=SEED, include_overlap=True):
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate IDs')
    allids=set(ids); old_inner=set(old_inner); exposed_fit=set(exposed_fit)
    if not (old_inner|exposed_fit)<=allids: raise ValueError('unknown exposed ID')
    groups=groups_for(rows)
    # Stable independently of CSV order, with a seeded tie-break for equivalent choices.
    groups.sort(key=lambda g:tuple(sorted(r['id'] for r in g)))
    order=list(range(len(groups))); random.Random(seed).shuffle(order)
    rank={g:i for i,g in enumerate(order)}
    assignment={}; conflicts=0
    for i,g in enumerate(groups):
        members={r['id'] for r in g}
        if members & old_inner:
            assignment[i]='inner_dev'
            conflicts += bool(members & exposed_fit)
        elif members & exposed_fit: assignment[i]='fit'
    protected_count=sum(len(groups[i]) for i in assignment)
    skills=sorted({r['skill'] for r in rows}); totals=Counter(r['skill'] for r in rows)
    target={s:max(1,round(totals[s]*.2)) for s in skills}
    counts={p:Counter() for p in ('fit','inner_dev','validation')}
    formats={p:Counter() for p in counts}; fmt_total=Counter(answer_format(r) for r in rows)
    def add(i,part):
        assignment[i]=part
        for row in groups[i]: counts[part][row['skill']]+=1; formats[part][answer_format(row)]+=1
    old_assign=assignment; assignment={}
    for i,p in old_assign.items(): add(i,p)
    # Add a minimal group for missing inner-dev skills only if two other groups
    # remain for fit and validation, preserving their higher-priority coverage.
    for skill in skills:
        if counts['inner_dev'][skill]: continue
        eligible=[i for i,g in enumerate(groups) if i not in assignment and any(r['skill']==skill for r in g)]
        if len(eligible)>=2 and (counts['fit'][skill] or len(eligible)>=3):
            add(min(eligible,key=lambda i:(len(groups[i]),rank[i])),'inner_dev')
    # Reserve a fit group for every skill before allocating validation.
    for skill in skills:
        if counts['fit'][skill]: continue
        eligible=[i for i,g in enumerate(groups) if i not in assignment and any(r['skill']==skill for r in g)]
        if eligible: add(min(eligible,key=lambda i:(len(groups[i]),rank[i])),'fit')
    # Greedily reduce total per-skill target error. Ties prefer sparse format
    # representation and then the fixed seeded ordering.
    while True:
        choices=[]
        for i,g in enumerate(groups):
            if i in assignment: continue
            composition=Counter(r['skill'] for r in g)
            benefit=sum(abs(target[s]-counts['validation'][s])-abs(target[s]-counts['validation'][s]-n) for s,n in composition.items())
            if benefit<=0: continue
            # Reward filling a missing skill above marginal size/format gains.
            coverage=sum(counts['validation'][s]==0 for s in composition)
            fs=Counter(answer_format(r) for r in g)
            format_gain=sum(abs(fmt_total[f]*.2-formats['validation'][f])-abs(fmt_total[f]*.2-formats['validation'][f]-n) for f,n in fs.items())
            choices.append((coverage,benefit,format_gain,-len(g),-rank[i],i))
        if not choices: break
        add(max(choices)[-1],'validation')
    for i in range(len(groups)):
        if i not in assignment: add(i,'fit')
    splits={p:sorted(r['id'] for i,g in enumerate(groups) if assignment[i]==p for r in g) for p in counts}
    table={s:{p:counts[p][s] for p in counts} for s in skills}
    result={'version':'v2','seed':seed,'grouping':{'normalization':'Unicode NFC; collapse whitespace runs to one ASCII space and strip; case and all other content preserved','scope':'all training rows across skills','guarantee':'equal normalized full statements stay together','limitation':'paraphrases and other similar wording are not deduplicated'},
            'splits':splits,'counts':{p:len(v) for p,v in splits.items()},'duplicate_groups':len(groups),'skill_counts':table,
            'answer_format_counts':{p:dict(formats[p]) for p in counts},
            'exclusions':{'previous_inner_ids':len(old_inner),'interface_fit_ids':len(exposed_fit),'protected_duplicate_group_rows':protected_count,'conflicting_exposure_groups':conflicts,'conflict_resolution':'inner_dev takes precedence; group remains outside validation'},
            'allocation':'per-skill 20% rounded, seeded deterministic tie-break; preserve prior inner IDs; add missing inner skills where fit and validation can remain; reserve fit, then maximize validation coverage and target closeness, with answer format as secondary tie-break'}
    validate(result,rows)
    if (old_inner|exposed_fit)&set(splits['validation']): raise ValueError('exposed ID in validation')
    if include_overlap: result['wording_overlap']=overlap(rows,splits)
    return result

def overlap(rows,splits):
    byid={r['id']:r for r in rows}
    def wording(r): return re.sub(r'\s+',' ',r['statement'].casefold()).strip()
    fit=[wording(byid[i]) for i in splits['fit']]
    buckets={}; byskill=defaultdict(Counter)
    for ident in splits['validation']:
        row=byid[ident]; text=wording(row); high=False
        for other in fit:
            matcher=SequenceMatcher(None,text,other,autojunk=False)
            if matcher.real_quick_ratio()>=.9 and matcher.quick_ratio()>=.9 and matcher.ratio()>=.9:
                high=True; break
        bucket='ge_0.90' if high else 'lt_0.90'
        buckets[ident]=bucket; byskill[row['skill']][bucket]+=1
    return {'metric':'SequenceMatcher(casefolded whitespace-normalized full statement, autojunk=False), maximum over all fit rows; threshold 0.90','buckets_by_id':buckets,
            'counts':dict(Counter(buckets.values())), 'by_skill':{s:{b:c[b] for b in ('ge_0.90','lt_0.90')} for s,c in sorted(byskill.items())},
            'interpretation':'wording overlap only; neither bucket proves semantic novelty'}

def freeze(path, manifest):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    manifest=dict(manifest); manifest['sha256']=digest(manifest)
    with path.open('x',encoding='utf-8') as f: json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True)
    return manifest['sha256']
