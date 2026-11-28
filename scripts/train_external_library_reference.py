"""Reuse real DeepAR/TFT library adapters on the frozen external windows."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scripts.train_reference_baseline import train_deepar,train_tft


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',choices=['deepar','tft'],required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    c=json.loads(Path(args.config).read_text());args.seed=c['seed'];torch.set_num_threads(1)
    spec=json.loads(Path('configs/revision/confirmation/reference_baselines.json').read_text());spec.update(max_epochs=c['max_epochs'],support_sizes=[100],sampling_seeds=[3042])
    root=Path(c['output'])/('smoke' if args.smoke else 'pilot')/args.model;root.mkdir(parents=True,exist_ok=True)
    (root/'status.json').write_text('{"status":"running"}\n')
    with np.load(c['windows']) as f:a={k:f[k] for k in f.files}
    try:
        metadata=(train_deepar if args.model=='deepar' else train_tft)(a,spec,args,root)
        if args.model=='deepar':
            with np.load(root/'forecast_m3042_n100.npz') as f:point=f['samples'].mean(1);times=f['seconds'];splits=f['splits'];actual=f['actual']
        else:
            with np.load(root/'quantiles.npz') as f:
                q=np.sort(f['quantiles'],axis=-1);probs=np.r_[0,f['probabilities'],1];point=np.trapezoid(np.concatenate([q[:,:,:1],q,q[:,:,-1:]],axis=-1),probs,axis=-1);times=f['seconds'];splits=f['splits'];actual=f['actual']
        np.savez_compressed(root/'point_forecasts.npz',mean=point,seconds=times,splits=splits,actual=actual)
        (root/'result.json').write_text(json.dumps(dict(status='completed_smoke' if args.smoke else 'completed',model=args.model,seed=args.seed,metadata=metadata,scope=c['scope'],selection='dataset validation period; fixed40epoch budget, not literal July for every dataset'),indent=2)+'\n')
        (root/'status.json').write_text('{"status":"completed"}\n')
    except Exception as e:
        (root/'status.json').write_text(json.dumps(dict(status='failed',error=str(e)))+'\n');raise


if __name__=='__main__':main()
