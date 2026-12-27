"""Reconcile the scored exports, aggregate the seeds and compare paired predictions."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median,mean,stdev
import hashlib
import sys
import numpy as np

def write(file,rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def summarize(out):
    groups=defaultdict(list)
    correct={}
    with np.load(out/'predictions.npz') as predictions, (out/'scores.csv').open() as f:
        for r in csv.DictReader(f):
            model=out/'models'/r['file']
            assert model.stat().st_size*8==int(r['model_bits'])
            assert hashlib.sha256(model.read_bytes()).hexdigest()==r['sha256']
            ok=predictions[model.stem]==predictions[r['dataset']]
            assert len(ok)==int(r['n'])==10000
            assert int(ok.sum())==int(r['correct'])==int(r['joint'])
            key=r['dataset'],r['method'],int(r['depth']),r['readout']
            groups[key].append(r)
            correct[key+(int(r['seed']),)]=ok
    results=[]
    for (name,k,d,readout),rows in groups.items():
        assert sorted(int(r['seed']) for r in rows)==[17,43,79]
        def total(field):return sum(int(r[field]) for r in rows)
        count=total('n')
        record=dict(dataset=name,method=k,depth=d,readout=readout,cases=count,
                    accuracy_pct=round(100*total('correct')/count,6),
                    accuracy_sd_pp=round(stdev(int(r['correct'])/100 for r in rows),6),
                    validation_ce=round(mean(float(r['validation_ce']) for r in rows),7),
                    bits_checked=count*784,bit_errors=total('bit_errors'),
                    exact_pct=100*total('exact')/count,stress_bits=784*total('stress_n'),
                    stress_errors=total('stress_bit_errors'),changed_pct=round(total('changed_bits')*100/(count*784),5),
                    unchanged=total('unchanged_images'))
        for field in ('active_layers','adjacent_effects','observed_permutations'):
            record['min_'+field]=min(int(r[field]) for r in rows)
        for field in ('model_bits','final_bits','scratch_bits','active_bits'):
            assert len({r[field] for r in rows})==1
            record[field]=int(rows[0][field])
        for stage in ['forward','class','reverse','total']:
            record[stage+'_us']=round(median(float(r[stage+'_us']) for r in rows),6)
        results.append(record)
    assert len(results) in (12,112)
    write(out/'summary.csv',results)
    # Bootstrap test images, keeping model/seed pairing fixed within each image.
    rng=np.random.default_rng(42)
    pairs=[]
    for name in ('MNIST','Fashion'):
        comparisons=[('Split','SplitPair'),('Split','SplitBits'),('Split','Zero'),('Thales','Random'),
                     ('D4','Reflect'),('D4Mix','D4'),('Ordered','Thales'),('Cross','Ordered')]
        if len(results)==12:
            comparisons=[('Local','LocalPair'),('Local','LocalBits')]
        for method,control in comparisons:
            for head in (('linear','mlp') if method in ('Split','Local') else ('linear',)):
                def counts(kind):
                    return sum(correct[name,kind,0 if kind=='Zero' else 32,head,seed].astype(int) for seed in (17,43,79))
                diff=counts(method)-counts(control)
                freq=np.bincount(diff+3,minlength=7)
                ds=rng.multinomial(len(diff),freq/len(diff),size=10000)
                lo,hi=np.quantile(ds@np.arange(-3,4)/len(diff)*100/3,[.025,.975])
                pairs.append(dict(dataset=name,method=method,control=control,head=head,
                                  diff_pp=round(diff.mean()*100/3,5),low95=round(lo,5),high95=round(hi,5)))
    write(out/'paired.csv',pairs)
    for subset in [results,[r for r in results if r['depth']==32],[r for r in results if r['depth']>0]]:
        print('rows',len(subset),'test and probe bits',sum(r['bits_checked'] for r in subset),
              sum(r['stress_bits'] for r in subset),'errors',sum(r['bit_errors']+r['stress_errors'] for r in subset))

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
