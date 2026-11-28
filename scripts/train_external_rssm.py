"""Scratch response-RSSM on fixed external windows, then causal continuous replay."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from weatherlatent.response_world_model import ResponseWorldModel
from weatherlatent.weather_rssm import variogram_loss
from weatherlatent.world_model import proper_sample_loss
from weatherlatent.external_world_data import tensors,filter_windows,persistent_states
from weatherlatent.strong_rssm_adapter import mean_rollout


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-config',default='configs/revision/external_suite_v1.json');p.add_argument('--dataset',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true');args=p.parse_args()
    suite=json.loads(Path(args.suite_config).read_text());c=suite['rssm'];dc=json.loads(Path(suite['datasets'][args.dataset]).read_text())
    root=Path(suite['output'])/args.dataset/('world_smoke' if args.smoke else 'world');root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42);device=torch.device(args.device)
    (root/'status.json').write_text('{"status":"running"}\n');(root/'config.json').write_text(json.dumps(dict(suite=suite,data=dc),indent=2)+'\n')
    with np.load(dc['windows']) as f:a={k:f[k] for k in f.files}
    v=tensors(a,device);target=torch.tensor(a['target'][:,169:],device=device)
    tr=np.flatnonzero(a['splits']=='train');va=np.flatnonzero(a['splits']=='validation');other=np.flatnonzero(a['splits']!='train')
    if args.smoke:tr=tr[:8];va=va[:8]
    # Fixed uniform validation subset caps repeated168h filtering cost; full
    # region validation/calibration forecasts generated after checkpoint freeze.
    if len(va)>128:va=va[np.linspace(0,len(va)-1,128).astype(int)]
    model=ResponseWorldModel(29,76,4,carry_belief=True,weather_memory=False).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    trace=[];best=float('inf');best_epoch=0;start=time.perf_counter();rng=np.random.default_rng(42)
    reuse=(not args.smoke and (root/'training.csv').exists() and (root/'best.pt').exists() and len(pd.read_csv(root/'training.csv'))==c['max_epochs'])
    if reuse:
        trace=pd.read_csv(root/'training.csv').to_dict('records')
        saved=torch.load(root/'best.pt',map_location=device,weights_only=False);model.load_state_dict(saved['state_dict']);best_epoch=saved['epoch']
        print('Existing complete40epoch training reused; resume forecast/export only',flush=True)
    for epoch in ([] if reuse else range(1,(2 if args.smoke else c['max_epochs'])+1)):
        model.train();order=rng.permutation(tr);losses=[];torch.manual_seed(420000+epoch)
        for k in range(0,len(order),c['batch_size']):
            ids=order[k:k+c['batch_size']];opt.zero_grad(set_to_none=True)
            h,m,cov,nll=model.filter_history(v['covariates'][ids],v['history'][ids],v['baseline'][ids],v['mask'][ids],c['burn_in'])
            draws=model.rollout(h,m,cov,v['future'][ids],v['future_baseline'][ids],c['training_samples'])[:,:,1:]
            loss=proper_sample_loss(target[ids],draws)+c['variogram_weight']*variogram_loss(target[ids],draws)+c['history_loss_weight']*nll.mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite world objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        row=dict(epoch=epoch,training_loss=float(np.mean(losses)),elapsed_seconds=time.perf_counter()-start)
        if args.smoke or epoch==1 or epoch%5==0:
            model.eval();torch.manual_seed(1042);values=[]
            for j in np.array_split(va,max(1,int(np.ceil(len(va)/64)))):
                h,m,cov=filter_windows(model,v,j)
                with torch.no_grad():draws=model.rollout(h,m,cov,v['future'][j],v['future_baseline'][j],c['validation_samples'])[:,:,1:]
                values.append(draws.cpu().numpy())
            from weatherlatent.metrics import fast_crps
            loss=fast_crps(a['actual'][va,1:],np.concatenate(values)*float(a['load_scale'])+float(a['load_center']))
            row['validation_crps']=loss
            if loss<best:
                best=loss;best_epoch=epoch;torch.save(dict(state_dict=model.state_dict(),epoch=epoch,config=c,metadata=dict(load_scale=float(a['load_scale']),load_center=float(a['load_center']))),root/'best.pt')
        trace.append(row);print(json.dumps(row),flush=True)
    pd.DataFrame(trace).to_csv(root/'training.csv',index=False)
    if args.smoke:
        (root/'result.json').write_text(json.dumps(dict(status='completed_smoke',best_epoch=best_epoch))+'\n');return
    saved=torch.load(root/'best.pt',map_location=device,weights_only=False);model.load_state_dict(saved['state_dict']);model.eval()
    # Replay on CPU: single-item GRU/filter passes avoid GPU kernel-launch cost.
    model=model.cpu();hh,mm,pp,resets=persistent_states(model,a,torch.device('cpu'))
    ids=other;h=torch.tensor(hh[ids]);m=torch.tensor(mm[ids]);cov=torch.tensor(pp[ids]);future=torch.tensor(a['features'][ids,168:]);baseline=future[:,:,26:28].mean(-1)
    nominal=mean_rollout(model,h,m,future,baseline).numpy();jac=[]
    for k in range(5):
        plus=m.clone();minus=m.clone();plus[:,k]+=.002;minus[:,k]-=.002
        jac.append((mean_rollout(model,h,plus,future,baseline)-mean_rollout(model,h,minus,future,baseline)).numpy()/.004*float(a['load_scale']))
    draws=[];torch.manual_seed(3042)
    for batch in np.array_split(np.arange(len(ids)),max(1,int(np.ceil(len(ids)/64)))):
        with torch.no_grad():out=model.rollout(h[batch],m[batch],cov[batch],future[batch],baseline[batch],100)[:,:,1:]
        draws.append(out.numpy()*float(a['load_scale'])+float(a['load_center']))
    samples=np.concatenate(draws);path=Path(dc['output'])/'pilot/world';path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'point_forecasts.npz',mean=samples.mean(1),actual=a['actual'][ids,1:],seconds=a['seconds'][ids],splits=a['splits'][ids])
    np.savez_compressed(path/'native_forecasts.npz',samples=samples,actual=a['actual'][ids,1:],seconds=a['seconds'][ids],splits=a['splits'][ids])
    np.savez_compressed(root/'geometry.npz',seconds=a['seconds'][ids],hidden=hh[ids],state_mean=mm[ids],state_covariance=pp[ids],future=future.numpy(),baseline=baseline.numpy(),nominal=nominal,jacobian=np.stack(jac,-1),load_scale=float(a['load_scale']))
    result=dict(status='completed',dataset=args.dataset,best_epoch=best_epoch,epochs=40,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        validation_origin_subset=len(va),validation_filter='168h fixed window; final inference uses continuous observed-only replay, resets only across missing stream hours',stream_gap_resets=resets,
        elapsed_seconds=time.perf_counter()-start,training_seconds_including_validation=float(trace[-1]['elapsed_seconds']),
        reused_training_checkpoint=reuse,simulated_weather=True,scope=suite['scope'])
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(root/'status.json').write_text('{"status":"completed"}\n');(path/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
