import hashlib, json, random, re
from collections import defaultdict, Counter
from difflib import SequenceMatcher

def create(rows, seed=20261202):
    # Similarity is evaluated only within a skill; connected components prevent leakage.
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(a,b): parent[root(a)]=root(b)
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['skill']].append(i)
    for indices in groups.values():
        normalized={i:re.sub(r'\s+', ' ', rows[i]['statement'].casefold()).strip() for i in indices}
        for pos,i in enumerate(indices):
            for j in indices[pos+1:]:
                if SequenceMatcher(None,normalized[i],normalized[j],autojunk=False).ratio() >= .90: union(i,j)
    components=defaultdict(list)
    for i in range(len(rows)): components[root(i)].append(i)
    rng=random.Random(seed); comps=list(components.values()); rng.shuffle(comps)
    comps.sort(key=len,reverse=True)
    result={'fit':[],'inner_dev':[],'validation':[]}; totals=Counter(); skill_counts=Counter(); format_counts=Counter()
    fractions={'fit':.725,'inner_dev':.075,'validation':.2}
    skill_total=Counter(r['skill'] for r in rows)
    def fmt(r): return 'fraction' if '/' in r['answer'] else 'decimal' if '.' in r['answer'] or ',' in r['answer'] else 'integer'
    format_total=Counter(fmt(r) for r in rows)
    for comp in comps:
        skills=Counter(rows[i]['skill'] for i in comp); formats=Counter(fmt(rows[i]) for i in comp)
        def cost(part):
            size=len(comp); f=fractions[part]
            return 10*((totals[part]+size-f*len(rows))**2-(totals[part]-f*len(rows))**2)/len(rows) + sum(((skill_counts[part,s]+n-f*skill_total[s])**2-(skill_counts[part,s]-f*skill_total[s])**2)/skill_total[s] for s,n in skills.items()) + .2*sum(((format_counts[part,s]+n-f*format_total[s])**2-(format_counts[part,s]-f*format_total[s])**2)/format_total[s] for s,n in formats.items())
        part=min(fractions,key=cost)
        for i in comp: result[part].append(rows[i]['id'])
        totals[part]+=len(comp)
        for k,v in skills.items(): skill_counts[part,k]+=v
        for k,v in formats.items(): format_counts[part,k]+=v
    for ids in result.values(): ids.sort()
    return {'seed':seed,'similarity_threshold':.9,'splits':result,'counts':dict(totals),'groups':len(components)}

def validate(manifest, rows):
    sets=[set(manifest['splits'][k]) for k in ('fit','inner_dev','validation')]
    if any(len(sets[i]) != len(manifest['splits'][k]) for i,k in enumerate(('fit','inner_dev','validation'))): raise ValueError('duplicate split ID')
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)): raise ValueError('overlapping splits')
    if set.union(*sets)!={r['id'] for r in rows}: raise ValueError('split coverage mismatch')

def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
