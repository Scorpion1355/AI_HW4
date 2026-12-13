import csv, json
from collections import Counter
from pathlib import Path

COLUMNS = ['id','skill','skill_title','statement','answer','steps','hints','typical_errors']

def load_train(path):
    path = Path(path)
    if path.name.lower() != 'train.csv': raise ValueError('only train.csv is permitted')
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS: raise ValueError('unexpected train schema')
        rows = list(reader)
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('duplicate training IDs')
    return rows

def audit(rows):
    out = {'rows':len(rows),'columns':COLUMNS,'skills':len(set(r['skill'] for r in rows)),
           'missing':{c:sum(not r[c].strip() for r in rows) for c in COLUMNS},'json':{}}
    for col in ('steps','hints','typical_errors'):
        types, item_types, keys = Counter(), Counter(), Counter()
        for row in rows:
            try: value = json.loads(row[col])
            except (ValueError, TypeError): types['invalid'] += 1; continue
            types[type(value).__name__] += 1
            if isinstance(value,list):
                for item in value:
                    item_types[type(item).__name__] += 1
                    if isinstance(item,dict): keys.update(item.keys())
        out['json'][col] = {'types':dict(types),'item_types':dict(item_types),'keys':dict(keys)}
    out['answer_formats'] = dict(Counter('fraction' if '/' in r['answer'] else 'decimal' if '.' in r['answer'] or ',' in r['answer'] else 'integer_or_other' for r in rows))
    return out
