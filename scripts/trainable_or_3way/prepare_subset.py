"""Create fixed AVDF1M train/dev ID/path lists without training or encoder inference."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    __package__='scripts.trainable_or_3way'
from .sampling import (ROOT,REGISTRY,ELIGIBILITY,DEFAULT_SUBSET,FORMAT,sha,rank,require,
                       select,joint,encode_rows,write_once,read_bundle)
from .common import Progress,WriterLock,status,stamp
from .data import decode_probe
from src.dataloader.metadata import load_records

POLICY = dict(version='joint_identity_largest_remainder_sha256_v1',
    candidates='Existing paired eligibility; both modality labels known; clip label equals modality OR',
    allocation='Joint video/audio class proportions by largest remainder; lexicographic joint ties',
    identity_allocation='Within each joint class, original identity sample proportions by largest remainder; seed-hash ties',
    sampling='Without replacement; lowest SHA256([seed,split,clip,sample_id]) within each identity/class',
    split='Preserve frozen manifest split and identity groups; no repartitioning',
    epoch='Fixed sample IDs for all epochs/models; only training order may shuffle',
    evaluation='No test subsampling; no performance-based selection',
    calibration='Existing source-dev reuse for head selection and score fusion; not independent calibration',
    cross_dataset_overlap='Cross-dataset original/identity overlap not established by this within-source sampling audit')


def metadata_summary(known, selected, manifest):
    import numpy as np
    ids = {s:{r.sample_id for r in selected[s]} for s in selected}
    stats = {(s,t):dict(n=0,originals=set(),audio_frames=[],video_frames=[],audio_model=Counter())
             for s in selected for t in ('candidates','selected')}
    owners = {}
    with manifest.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            s,sid = row['split'],row['sample_id']
            original = row.get('original_group_id')
            require(original, 'Missing original-video group: '+sid)
            if original in owners:
                require(owners[original]==s, 'Original video crosses frozen splits')
            else:
                owners[original]=s
            if s not in known or sid not in known[s]:
                continue
            for tag in ('candidates','selected'):
                if tag=='selected' and sid not in ids[s]:
                    continue
                out=stats[s,tag];meta=row.get('metadata',{})
                out['n']+=1;out['originals'].add(original)
                out['audio_model'][str(meta.get('audio_model'))]+=1
                for name in ('audio_frames','video_frames'):
                    v=meta.get(name)
                    if isinstance(v,(int,float)) and np.isfinite(v):
                        out[name].append(v)
    result={}
    for (s,tag),v in stats.items():
        d=dict(n=v['n'],unique_original_videos=len(v['originals']),
               audio_model=dict(sorted(v['audio_model'].items())))
        for name in ('audio_frames','video_frames'):
            values=v[name]
            d[name]=dict(n=len(values),quantiles=dict(zip(('min','p25','median','p75','max'),
                map(float,np.quantile(values,[0,.25,.5,.75,1]))))) if values else None
        result.setdefault(s,{})[tag]=d
    return dict(distributions=result,original_video_cross_split_overlap=0,
                length_units='Raw metadata audio_frames/video_frames; not remeasured duration in seconds')


def build(output, seed=42, train_count=14724, dev_count=3147, decode_per_class=1):
    import torch
    torch.set_num_threads(4)
    output=Path(output).resolve()
    require(decode_per_class>0, 'decode_per_class must be positive')
    require(train_count>0 and dev_count>0, 'Train/dev counts must be positive')
    output.mkdir(parents=True,exist_ok=True)
    with WriterLock(output):
        descriptor=output/'selection.json'
        if descriptor.exists():
            bundle=read_bundle(descriptor)
            d=bundle['descriptor']
            require(d['seed']==seed and d['sizes']==dict(train=train_count,dev=dev_count)
                    and d['decode_per_class']==decode_per_class,
                    'Existing subset has different settings; use another output')
            status('SUBSET COMPLETE','Existing fixed lists verified; no resampling: '+str(descriptor))
            return d
        before=dict(registry_sha256=sha(REGISTRY),eligibility_sha256=sha(ELIGIBILITY))
        registry=json.loads(REGISTRY.read_text(encoding='utf-8'))
        entry=registry['datasets']['AVDF1M']
        manifest=Path(entry['manifest'])
        if not manifest.is_absolute(): manifest=ROOT/manifest
        selected={};details={};known={}
        for split,n in (('train',train_count),('dev',dev_count)):
            status('SUBSET CANDIDATES',split+' reading canonical metadata and eligibility')
            rows=load_records('AVDF1M',split,task='paired')
            chosen,detail=select(rows,n,seed,split)
            selected[split]=chosen;details[split]=detail
            known[split]={r.sample_id for r in rows if r.video_label is not None and r.audio_label is not None}
            status('SUBSET SELECT',split+' '+str(detail))
        for key in ('sample_id','group_id','media_path'):
            require(not ({getattr(r,key) for r in selected['train']} &
                         {getattr(r,key) for r in selected['dev']}), 'Selected split overlap: '+key)
        status('SUBSET AUDIT','Checking original-video groups and metadata distributions')
        metadata=metadata_summary(known,selected,manifest)
        del known,rows
        stamps={};bar=Progress('SUBSET FILE CHECK',train_count+dev_count)
        for split,rr in selected.items():
            for r in rr:
                require(r.media_path.is_absolute() and r.media_path.is_file(),
                        'Selected media missing: '+r.sample_id+' | '+str(r.media_path))
                stamps[r.sample_id]=stamp(r);bar.update(len(stamps),split)
        probes=[]
        for split,rr in selected.items():
            for k in ('00','01','10','11'):
                candidates=sorted((r for r in rr if joint(r)==k),
                    key=lambda r:rank(seed,split,'decode',r.sample_id))
                probes.extend(candidates[:decode_per_class])
        decoded=[];bar=Progress('SUBSET DECODE CHECK',len(probes))
        for r in probes:
            require(stamp(r)==stamps[r.sample_id], 'Selected media changed before decoding')
            try:
                value=decode_probe(r)
            except Exception as error:
                raise ValueError('Subset decode failed: '+r.sample_id+' | '+str(error)) from error
            require(stamp(r)==stamps[r.sample_id], 'Selected media changed during decoding')
            value.update(split=r.split,joint=joint(r));decoded.append(value)
            bar.update(len(decoded),r.sample_id)
        require(before==dict(registry_sha256=sha(REGISTRY),eligibility_sha256=sha(ELIGIBILITY)),
                'Metadata changed while sampling')
        require(sha(manifest)==entry['sha256'],'Manifest changed while sampling')
        summary=dict(dataset='AVDF1M',seed=seed,sizes=dict(train=train_count,dev=dev_count),
            splits=details,metadata_audit=metadata,
            local_validation=dict(files_checked=len(stamps),decoded_count=len(decoded),decoded=decoded,
                all_media_decoded=len(decoded)==len(stamps),
                remaining='Production decoding stops on errors; no silent sample replacement'),
            training_started=False,test_subsampled=False)
        files={}
        for split,rr in selected.items():
            for ext,content in zip(('jsonl','csv'),encode_rows(rr)):
                name=split+'.'+ext;write_once(output/name,content);files[name]=sha(output/name)
        content=(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
        write_once(output/'summary.json',content);files['summary.json']=sha(output/'summary.json')
        d=dict(format=FORMAT,dataset='AVDF1M',seed=seed,
            sizes=dict(train=train_count,dev=dev_count),policy=POLICY,files=files,
            **before,manifest_sha256=entry['sha256'],decode_per_class=decode_per_class,
            builder_sha256=sha(__file__),sampler_sha256=sha(Path(__file__).with_name('sampling.py')))
        write_once(descriptor,(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
        read_bundle(descriptor)
        status('SUBSET COMPLETE',str(descriptor)+' | train='+str(train_count)+' dev='+str(dev_count)+' | no training')
        return d


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_SUBSET.parent)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-count',type=int,default=14724)
    p.add_argument('--dev-count',type=int,default=3147)
    p.add_argument('--decode-per-class',type=int,default=1)
    return p


if __name__=='__main__':
    a=parser().parse_args()
    build(a.output,a.seed,a.train_count,a.dev_count,a.decode_per_class)
