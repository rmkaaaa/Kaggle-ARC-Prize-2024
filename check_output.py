from pathlib import Path
import json
import numpy as np

def validate(pred, counts):
    if set(pred)!=set(counts):
        raise ValueError('Incorrect task IDs')
    for k,items in pred.items():
        if len(items)!=counts[k]:
            raise ValueError('Wrong query count')
        for row in items:
            if set(row)!={'attempt_1','attempt_2'}:
                raise ValueError('Expected two attempts')
            for attempt in row.values():
                a = np.asarray(attempt)
                if a.ndim!=2 or min(a.shape)<1 or max(a.shape)>30 or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>9:
                    raise ValueError('Invalid grid')

if __name__=='__main__':
    tasks = {p.stem:json.loads(p.read_text())['test'] for p in Path('data/evaluation').glob('*.json')}
    pred = json.loads(Path('output/submission.json').read_text())
    validate(pred,{k:len(v) for k,v in tasks.items()})
    print(sum(all(t['output'] in r.values() for r,t in zip(pred[k],v)) for k,v in tasks.items()),len(tasks))
