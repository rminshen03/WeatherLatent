"""Train classic/TimeXer point references or infer official Chronos-2 forecasts."""
import argparse
import importlib.metadata
import json
import time
from pathlib import Path
import numpy as np
import torch
from weatherlatent.paper_baselines import build_model


def xgb_features(a,ids):
    hist=a['target'][ids,:168];mask=np.isfinite(hist)
    hist=np.nan_to_num(hist,nan=0.)
    known=a['features'][ids]
    summary=np.column_stack([known[:,:168,:4].mean(1),known[:,144:168,:4].mean(1),hist.mean(1),hist.std(1),hist[:,-24:].mean(1)])
    shared=np.column_stack([hist,mask,summary,known[:,168:].reshape(len(ids),-1)])
    repeated=np.repeat(shared,25,axis=0)
    return np.column_stack([repeated,known[:,168:].reshape(-1,29),np.tile(np.arange(25)/24,len(ids))])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['xgboost','lstm','transformer','timexer','chronos2'],required=True)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--config',default='configs/revision/spatial_weather_v1/expanded_equal/load.json');args=parser.parse_args()
    c=json.loads(Path(args.config).read_text())
    root=Path(c['output'])/('smoke' if args.smoke else 'pilot')/args.model;root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(c,indent=2)+'\n');(root/'status.json').write_text('{"status":"running"}\n')
    torch.set_num_threads(1);torch.manual_seed(c['seed']);np.random.seed(c['seed'])
    with np.load(c['windows']) as f:a={k:f[k] for k in f.files}
    train=np.flatnonzero(a['splits']=='train');val=np.flatnonzero(a['splits']=='validation');ids=np.flatnonzero(a['splits']!='train')
    assert (a['seconds'][train]+86400<a['seconds'][val].min()).all()
    assert (a['seconds'][val]+86400<a['seconds'][a['splits']=='test'].min()).all()
    if args.smoke:train=train[:8];val=val[:8];ids=np.r_[val,np.flatnonzero(a['splits']=='test')[:8]]
    started=time.perf_counter();metadata={};trace=[]
    try:
        if args.model=='xgboost':
            from xgboost import XGBRegressor
            spec=dict(c['xgboost'])
            if args.smoke:spec['n_estimators']=3;spec['early_stopping_rounds']=2
            model=XGBRegressor(**spec,random_state=c['seed'],objective='reg:squarederror')
            residual=a['target'][:,168:]-a['features'][:,168:,26:28].mean(-1)
            model.fit(xgb_features(a,train),residual[train].reshape(-1),eval_set=[(xgb_features(a,val),residual[val].reshape(-1))],verbose=False)
            point=model.predict(xgb_features(a,ids)).reshape(-1,25)+a['features'][ids,168:,26:28].mean(-1)
            model.save_model(root/'model.ubj');metadata={'library':'xgboost','version':importlib.metadata.version('xgboost'),'best_iteration':int(model.best_iteration),'parameters':None}
        elif args.model=='chronos2':
            from chronos import Chronos2Pipeline
            pipeline=Chronos2Pipeline.from_pretrained(c['chronos_model'],device_map=args.device,torch_dtype=torch.float32)
            records=[]
            for i in ids:
                records.append(dict(target=a['target'][i,:168],past_covariates={f'cov{k}':a['features'][i,:168,k] for k in range(29)},
                    future_covariates={f'cov{k}':a['features'][i,168:,k] for k in range(29)}))
            forecasts=pipeline.predict(records,prediction_length=25,context_length=168,batch_size=c['chronos_batch_size'],cross_learning=False)
            quantiles=np.stack([f[0].cpu().numpy().T for f in forecasts])
            probabilities=np.array(pipeline.quantiles)
            quantiles=np.sort(quantiles,axis=-1)
            point=np.trapezoid(np.concatenate([quantiles[:,:,:1],quantiles,quantiles[:,:,-1:]],axis=-1),np.r_[0,probabilities,1],axis=-1)
            np.savez_compressed(root/'native_quantiles.npz',quantiles=quantiles*float(a['load_scale'])+float(a['load_center']),probabilities=probabilities,
                seconds=a['seconds'][ids],splits=a['splits'][ids],actual=a['actual'][ids])
            metadata={'library':'chronos-forecasting','version':importlib.metadata.version('chronos-forecasting'),'pretrained':True,'fine_tuned':False,'cross_learning':False,
                'parameters':sum(p.numel() for p in pipeline.model.parameters()),'native_joint_paths':False,'point':'integral of native quantiles with constant tails'}
        else:
            device=torch.device(args.device)
            if device.type=='cuda':torch.cuda.set_device(device);torch.cuda.reset_peak_memory_stats(device)
            hist=a['target'][:,:168];mask=np.isfinite(hist)
            history=np.concatenate([np.nan_to_num(hist,nan=0.)[:,:,None],a['features'][:,:168],mask[:,:,None]],axis=-1)
            history=torch.tensor(history,dtype=torch.float32,device=device)
            future=torch.tensor(a['features'][:,168:],device=device);known=torch.tensor(a['features'],device=device)
            target=torch.tensor(a['target'][:,168:],device=device)
            model=build_model(args.model,c).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
            best=float('inf');best_epoch=None;rng=np.random.default_rng(c['seed'])
            for epoch in range(1,(2 if args.smoke else c['max_epochs'])+1):
                model.train();losses=[]
                for offset in range(0,len(train),c['batch_size']):
                    if offset==0:order=rng.permutation(train)
                    j=order[offset:offset+c['batch_size']];optimizer.zero_grad(set_to_none=True)
                    pred=model(history[j],future[j],known[j]);loss=(pred-target[j]).square().mean()
                    if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    predicted=torch.cat([model(history[j],future[j],known[j]) for j in np.array_split(val,max(1,int(np.ceil(len(val)/32))))])
                    vl=float((predicted-target[val]).square().mean())
                trace.append(dict(epoch=epoch,training_mse=float(np.mean(losses)),validation_mse=vl,elapsed_seconds=time.perf_counter()-started))
                if vl<best:
                    best=vl;best_epoch=epoch;torch.save({'state_dict':model.state_dict(),'config':c,'epoch':epoch},root/'best.pt')
                print(json.dumps(trace[-1]),flush=True)
            saved=torch.load(root/'best.pt',map_location=device,weights_only=False);model.load_state_dict(saved['state_dict']);model.eval()
            with torch.no_grad():point=torch.cat([model(history[j],future[j],known[j]) for j in np.array_split(ids,max(1,int(np.ceil(len(ids)/32))))]).cpu().numpy()
            metadata={'library':'PyTorch' if args.model!='timexer' else 'official TimeXer core with future-exogenous projection adapter',
                'version':torch.__version__,'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,'epochs':len(trace),
                'peak_cuda_allocated_mb':torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None}
            if args.model=='timexer':metadata['adaptation']='Official endogenous embedding, attention and head; exogenous token projection extends from168 to193 to include known future weather. Not unmodified official benchmark protocol.'
        point=np.asarray(point)*float(a['load_scale'])+float(a['load_center'])
        if not np.isfinite(point).all():raise ValueError('nonfinite forecast')
        np.savez_compressed(root/'point_forecasts.npz',mean=point[:,1:],actual=a['actual'][ids,1:],seconds=a['seconds'][ids],splits=a['splits'][ids])
        pdtrace=__import__('pandas').DataFrame(trace);pdtrace.to_csv(root/'training.csv',index=False)
        result=dict(status='completed_smoke' if args.smoke else 'completed',model=args.model,seed=c['seed'],n_forecasts=len(ids),
            elapsed_seconds=time.perf_counter()-started,device=args.device,metadata=metadata,scope=c['scope'])
        (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(root/'status.json').write_text('{"status":"completed"}\n');print(json.dumps(result),flush=True)
    except Exception as error:
        (root/'status.json').write_text(json.dumps(dict(status='failed',error=str(error)))+'\n');raise


if __name__=='__main__':main()
