"""Portable offline verification and table reproduction. Python 3.11+, stdlib only.

When distributed as reproduce.py, run beside manifest.json and results.zip.
No model loading, GPU access, credentials, package installation, or network calls.
"""
from pathlib import Path,PurePosixPath
import argparse,csv,hashlib,json,math,statistics,zipfile
from collections import defaultdict

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def metrics(y,p):
    assert len(y)==len(p)>0
    supports=[];scores=[]
    for k in range(12):
        actual=y.count(k);positive=p.count(k);tp=sum(a==b==k for a,b in zip(y,p))
        supports.append(actual);scores.append(2*tp/(actual+positive) if actual+positive else 0.)
    return {'macro_f1':statistics.mean(scores),'accuracy':sum(a==b for a,b in zip(y,p))/len(y),
            'weighted_f1':sum(f*n for f,n in zip(scores,supports))/len(y)}
def check(actual,saved):
    for k,v in actual.items():assert math.isclose(v,saved[k],abs_tol=1e-12),(k,v,saved[k])
def aggregate(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [{**dict(zip(keys,k)),'n':len(v),**{f+'_mean':statistics.mean(r[f] for r in v) for f in fields},
             **{f+'_sd':statistics.stdev(r[f] for r in v) if len(v)>1 else 0. for f in fields}} for k,v in sorted(groups.items())]
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(base):
    base=base.resolve();manifest=read(base/'manifest.json')
    for name,checksum in manifest['files'].items():
        rel=PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name
        assert sha(base.joinpath(*rel.parts))==checksum,name
    extracted=base/'results';extracted.mkdir(exist_ok=True)
    with zipfile.ZipFile(base/'results.zip') as z:
        assert z.testzip() is None
        for info in z.infolist():
            rel=PurePosixPath(info.filename)
            assert not rel.is_absolute() and '..' not in rel.parts and ':' not in info.filename and '\\' not in info.filename
            assert (info.external_attr>>16)&0o170000 != 0o120000,'Symlink entry'
            target=extracted.joinpath(*rel.parts);assert target.resolve().is_relative_to(extracted.resolve())
            if info.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            payload=z.read(info);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==payload,'Existing extraction differs: '+info.filename
            else:target.write_bytes(payload)
    roots=[extracted/f'shard{i}' for i in range(1,5)]
    protocols=[read(r/'protocol.json') for r in roots]
    assert len({digest(p) for p in protocols})==1
    ph=digest(protocols[0]);assert ph==manifest['protocol_hash']
    assert sha(base/'data/promise_exp.csv')==protocols[0]['dataset_sha256']
    assert sha(base/'code/serf_k1_suite.py')==protocols[0]['runner_sha256']
    labels=protocols[0]['labels'];risky={labels.index(k) for k in protocols[0]['risky_labels']}
    rows=[];route_rows=[];random_rows=[];cost_rows=[];hash_checks=metric_checks=0;seen=set()
    for root in roots:
        jobs={j['id']:j for j in read(root/'jobs.json')['jobs']}
        markers=list(root.glob('*/complete.json'))
        assert {p.parent.name for p in markers}==set(jobs)
        for marker in markers:
            job=jobs[marker.parent.name];assert job['id'] not in seen;seen.add(job['id'])
            done=read(marker);assert done['status']=='RUN_VERIFIED'
            split=read(marker.parent/'split.json')
            identity={'job':job,'protocol_hash':ph,'split' if job['model']=='tfidf_svm' else 'split_fingerprint':split['fingerprint']}
            assert done['identity_hash']==digest(identity)
            for name,h in done['files'].items():
                if name.endswith(('.pt','.pkl')):continue
                assert sha(marker.parent/name)==h;hash_checks+=1
            parts=[set(split['source_rows'][s]) for s in ['train','validation','test']]
            assert set.union(*parts)==set(range(969)) and not any(parts[a]&parts[b] for a,b in [(0,1),(0,2),(1,2)])
            if job['kind']=='project':
                sets=[set(split['projects'][s]) for s in ['train','validation','test']]
                assert not any(sets[a]&sets[b] for a,b in [(0,1),(0,2),(1,2)])
            for part in ['validation','test']:
                obj=read(marker.parent/(part+'.json'));meta=obj['meta'];records=obj['records']
                assert meta['protocol_hash']==ph and meta['split_fingerprint']==split['fingerprint']
                assert {r['source_row_index'] for r in records}==set(split['source_rows'][part])
                assert len(records)==len({r['sample_id'] for r in records})
                assert meta['checkpoint_sha256']==done['files']['best.pkl' if job['model']=='tfidf_svm' else 'best.pt']
                actual=metrics([r['y_true'] for r in records],[r['prediction'] for r in records])
                check(actual,read(marker.parent/(part+'_metrics.json')));metric_checks+=1
            rows.append({**job,**actual})
        for rp in root.glob('*_routing_*/results.json'):
            kind,seed,_,train=rp.parent.name.split('_');seed=int(seed);train=int(train)
            selector=read(root/f'{kind}_{seed}_electra_{train}/test.json')['records']
            fusion=read(root/f'{kind}_{seed}_electra_roberta_{train}/test.json')['records']
            by_id={r['sample_id']:r for r in fusion};fusion=[by_id[r['sample_id']] for r in selector]
            pred=read(rp.parent/'predictions_by_variant.json');result=read(rp);thresholds=read(rp.parent/'thresholds_validation_only.json')
            assert pred['sample_ids']==[r['sample_id'] for r in selector]
            y=[r['y_true'] for r in selector]
            for family,modes in result['results'].items():
                for mode,saved in modes.items():
                    t=thresholds['full'] if family=='fixed_full_thresholds' else thresholds[mode]
                    expected=[];masks=[]
                    for e,f in zip(selector,fusion):
                        p=sorted(e['probabilities'],reverse=True);c=p[0]<t['tau'];m=p[0]-p[1]<t['delta'];r=e['prediction'] in risky
                        mask={'selector_only':False,'always_fusion':True,'confidence_only':c,'margin_only':m,
                              'risky_class_only':r,'no_risky_class':c or m,'full':c or m or r}[mode]
                        masks.append(mask);expected.append(f['prediction'] if mask else e['prediction'])
                    assert expected==pred['predictions'][family+':'+mode]
                    actual=metrics(y,expected);check(actual,saved);metric_checks+=1
                    assert math.isclose(statistics.mean(masks),saved['route_rate'],abs_tol=1e-12)
                    route_rows.append({'kind':kind,'family':family,'mode':mode,**actual,'route_rate':saved['route_rate']})
            random_rows.append({'kind':kind,'macro_f1':statistics.mean(result['random_macro_f1'])})
            b=read(rp.parent/'matched_benchmark.json')
            for mode in ['selector_only','static_fusion','serf_full']:
                q=b[mode];assert q['validation_samples']==64
                cost_rows.append({'kind':kind,'mode':mode,'p50_ms':q['latency_p50_ms'],'p95_ms':q['latency_p95_ms'],
                                  'throughput_b16':q['throughput']['16'],'allocated_mib_b1':q['peak_allocated_bytes']/1024**2})
    assert len(seen)==150 and metric_checks==552 and hash_checks==1188
    model_table=aggregate(rows,['kind','model'],['macro_f1','accuracy','weighted_f1'])
    route_table=aggregate(route_rows,['kind','family','mode'],['macro_f1','accuracy','weighted_f1','route_rate'])
    costs=aggregate(cost_rows,['kind','mode'],['p50_ms','p95_ms','throughput_b16','allocated_mib_b1'])
    frozen=read(extracted/'statistics/statistics.json')
    for r in model_table:
        expected=next(x for x in frozen['base_summary'] if x['kind']==r['kind'] and x['model']==r['model'])
        assert r['n']==expected['n']
        for key in ['macro_f1','accuracy','weighted_f1']:
            assert math.isclose(r[key+'_mean'],expected[key]['mean'],abs_tol=1e-12)
            assert math.isclose(r[key+'_sd'],expected[key]['sd'],abs_tol=1e-12)
    output=base/'reproduced';output.mkdir(exist_ok=True)
    primary=[r for r in model_table if r['model']!='modernbert_electra']
    for r in route_table:
        if r['family']=='fixed_full_thresholds' and r['mode']=='full':
            primary.append({'kind':r['kind'],'model':'full_serf','n':r['n'],**{k:r[k] for k in model_table[0] if k not in ['kind','model','n']}})
    write_csv(output/'main_models.csv',primary)
    write_csv(output/'all_model_configurations.csv',model_table)
    write_csv(output/'routing.csv',route_table);write_csv(output/'matched_costs.csv',costs)
    report={'status':'OFFLINE_REPRODUCTION_PASS','fits':len(seen),'non_weight_hashes':hash_checks,
            'prediction_metric_checks':metric_checks,'weights_loaded':False,'gpu_used':False,'network_used':False,
            'training_reproduced':False,'random_mask_draws_regenerated':False,
            'scope':'Recomputed prediction metrics, routing-mask application, descriptive tables and saved cost summaries; excludes retraining and timing replay. Random-control scores and bootstrap CIs are retained artifacts, not independently regenerated here.'}
    (output/'reproduction_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package-dir',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();run(args.package_dir)
