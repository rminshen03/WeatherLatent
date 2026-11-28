"""Real GluonTS DeepAR and PyTorch Forecasting TFT on as-of-issued windows."""
import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def records(cache, indices, predict=False):
    from gluonts.dataset.common import ListDataset
    result=[]
    for index in indices:
        start=pd.Timestamp(int(cache['seconds'][index])-168*3600,unit='s')
        result.append({'item_id':str(index),'start':pd.Period(start,freq='h'),
            'target':cache['target'][index,:168] if predict else cache['target'][index],
            'feat_dynamic_real':cache['features'][index].T})
    return ListDataset(result,freq='h')


def train_deepar(cache,config,args,root):
    from gluonts.torch.model.deepar import DeepAREstimator
    from gluonts.transform.sampler import ValidationSplitSampler
    from lightning.pytorch import seed_everything
    from lightning.pytorch.loggers import CSVLogger
    seed_everything(args.seed,workers=True)
    train=np.flatnonzero(cache['splits']=='train')
    val=np.flatnonzero(cache['splits']=='validation')
    targets=np.flatnonzero(cache['splits']!='train')
    if args.smoke:
        train,val,targets=train[:8],val[:8],np.r_[val[:8],np.flatnonzero(cache['splits']=='test')[:8]]
    spec=config['deepar']
    epochs=2 if args.smoke else config['max_epochs']
    estimator=DeepAREstimator(freq='h',prediction_length=25,context_length=spec['context_length'],
        num_layers=spec['num_layers'],hidden_size=spec['hidden_size'],lags_seq=spec['lags_seq'],
        num_feat_dynamic_real=cache['features'].shape[-1],scaling=False,lr=config['learning_rate'],
        batch_size=config['batch_size'],num_batches_per_epoch=max(1,math.ceil(len(train)/config['batch_size'])),
        train_sampler=ValidationSplitSampler(min_future=25),validation_sampler=ValidationSplitSampler(min_future=25),
        trainer_kwargs={'max_epochs':epochs,'accelerator':'gpu','devices':[args.gpu],
            'default_root_dir':str(root),'logger':CSVLogger(str(root/'training_log')),
            'enable_progress_bar':False,'deterministic':True,'enable_model_summary':False})
    torch.cuda.synchronize(args.gpu)
    training_started=time.perf_counter()
    result=estimator.train_model(records(cache,train),validation_data=records(cache,val),cache_data=True)
    torch.cuda.synchronize(args.gpu)
    training_seconds=time.perf_counter()-training_started
    if result.trainer.current_epoch < epochs-1 or str(result.trainer.state.status.value)!='finished':
        raise RuntimeError('GluonTS did not finish the configured training budget; do not silently accept recovery checkpoint')
    (root/'predictor').mkdir(exist_ok=True)
    result.predictor.serialize(root/'predictor')
    forecast_data=records(cache,targets,predict=True)
    for seed in config.get('sampling_seeds',[3042,3043,3044]):
        for support in config['support_sizes']:
            torch.manual_seed(seed)
            forecasts=list(result.predictor.predict(forecast_data,num_samples=support))
            draws=np.stack([f.samples for f in forecasts])[:,:,1:]
            draws=draws*float(cache['load_scale'])+float(cache['load_center'])
            np.savez_compressed(root/f'forecast_m{seed}_n{support}.npz',samples=draws,seconds=cache['seconds'][targets],splits=cache['splits'][targets],actual=cache['actual'][targets,1:])
    return {'library':'GluonTS','version':importlib.metadata.version('gluonts'),
            'parameters':sum(p.numel() for p in result.trained_net.parameters()),
            'training_seconds_including_validation':training_seconds,
            'completed_epochs':result.trainer.current_epoch,'selection':'July val_loss, Student-t likelihood',
            'history_consumed':168,'dynamic_feature_count':cache['features'].shape[-1]}


def tft_frame(cache,indices,hide_future=False):
    frames=[]
    for index in indices:
        target=cache['target'][index].copy()
        if hide_future:
            target[168:]=0.
        frame=pd.DataFrame(cache['features'][index],columns=[f'cov{k}' for k in range(cache['features'].shape[-1])])
        frame['target']=np.nan_to_num(target,nan=0.)
        frame['history_target_observed']=np.r_[np.isfinite(cache['target'][index,:168]),np.zeros(25)].astype(float)
        frame['time_idx']=np.arange(len(frame))
        frame['issue_id']=f'{index:07d}'
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def train_tft(cache,config,args,root):
    from lightning.pytorch import Trainer,seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from pytorch_forecasting import TimeSeriesDataSet,TemporalFusionTransformer
    from pytorch_forecasting.data import TorchNormalizer,NaNLabelEncoder
    from pytorch_forecasting.metrics import QuantileLoss
    seed_everything(args.seed,workers=True)
    train=np.flatnonzero(cache['splits']=='train')
    val=np.flatnonzero(cache['splits']=='validation')
    targets=np.flatnonzero(cache['splits']!='train')
    if args.smoke:
        train,val,targets=train[:8],val[:8],np.r_[val[:8],np.flatnonzero(cache['splits']=='test')[:8]]
    covariates=[f'cov{k}' for k in range(cache['features'].shape[-1])]+['history_target_observed']
    dataset=TimeSeriesDataSet(tft_frame(cache,train),time_idx='time_idx',target='target',group_ids=['issue_id'],
        min_encoder_length=168,max_encoder_length=168,min_prediction_length=25,max_prediction_length=25,
        time_varying_known_reals=covariates,time_varying_unknown_reals=['target'],
        categorical_encoders={'issue_id':NaNLabelEncoder(add_nan=True)},target_normalizer=TorchNormalizer(method='identity'),
        add_relative_time_idx=True,randomize_length=None)
    validation=TimeSeriesDataSet.from_dataset(dataset,tft_frame(cache,val),predict=True,stop_randomization=True)
    spec=config['tft']
    model=TemporalFusionTransformer.from_dataset(dataset,hidden_size=spec['hidden_size'],lstm_layers=spec['lstm_layers'],
        attention_head_size=spec['attention_head_size'],hidden_continuous_size=spec['hidden_continuous_size'],
        dropout=spec['dropout'],learning_rate=config['learning_rate'],loss=QuantileLoss(spec['quantiles']),
        output_size=len(spec['quantiles']),log_interval=-1)
    checkpoint=ModelCheckpoint(dirpath=root/'checkpoints',monitor='val_loss',mode='min',save_top_k=1)
    trainer=Trainer(max_epochs=2 if args.smoke else config['max_epochs'],accelerator='gpu',devices=[args.gpu],
        callbacks=[checkpoint],logger=CSVLogger(str(root/'training_log')),enable_progress_bar=False,
        deterministic='warn',enable_model_summary=False,gradient_clip_val=1.)
    torch.cuda.synchronize(args.gpu)
    training_started=time.perf_counter()
    trainer.fit(model,train_dataloaders=dataset.to_dataloader(train=True,batch_size=config['batch_size'],num_workers=0),
                val_dataloaders=validation.to_dataloader(train=False,batch_size=config['batch_size'],num_workers=0))
    torch.cuda.synchronize(args.gpu)
    training_seconds=time.perf_counter()-training_started
    model=TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
    prediction=TimeSeriesDataSet.from_dataset(dataset,tft_frame(cache,targets,hide_future=True),predict=True,stop_randomization=True)
    forecast=model.predict(prediction.to_dataloader(train=False,batch_size=32,num_workers=0),mode='quantiles',return_index=True,
        trainer_kwargs={'accelerator':'gpu','devices':[args.gpu],'enable_progress_bar':False,'logger':False})
    indices=forecast.index.issue_id.astype(int).to_numpy()
    assert set(indices)==set(targets)
    order=np.argsort(indices)
    indices=indices[order]
    quantiles=forecast.output.detach().cpu().numpy()[order,1:]
    quantiles=quantiles*float(cache['load_scale'])+float(cache['load_center'])
    np.savez_compressed(root/'quantiles.npz',quantiles=quantiles,probabilities=np.array(spec['quantiles']),
        seconds=cache['seconds'][indices],splits=cache['splits'][indices],actual=cache['actual'][indices,1:])
    return {'library':'PyTorch Forecasting','version':importlib.metadata.version('pytorch-forecasting'),
            'parameters':sum(p.numel() for p in model.parameters()),
            'training_seconds_including_validation':training_seconds,
            'selection':'July validation quantile loss','history_consumed':168,
            'checkpoint':checkpoint.best_model_path,'note':'Library TFT reference adaptation, not authors original TensorFlow code',
            'determinism':'Seeded; warn-only deterministic algorithms because CUDA linear upsampling backward has no deterministic implementation'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',default='isne_shared_weather')
    parser.add_argument('--model',choices=['deepar','tft'],required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--gpu',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    config=json.loads(Path('configs/revision/confirmation/reference_baselines.json').read_text())
    root=Path('reports/revision/confirmation_v1')/args.dataset/'references'/('smoke' if args.smoke else 'pilot')/f'{args.model}_s{args.seed}'
    root.mkdir(parents=True,exist_ok=True)
    (root/'status.json').write_text('{"status":"running"}\n')
    (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    with np.load(Path('reports/revision/confirmation_v1')/args.dataset/'reference_windows/windows.npz') as archive:
        cache={key:archive[key] for key in archive.files}
    started=time.perf_counter()
    try:
        metadata=(train_deepar if args.model=='deepar' else train_tft)(cache,config,args,root)
    except Exception as error:
        (root/'status.json').write_text(json.dumps({'status':'failed','error':str(error)})+'\n')
        raise
    metadata.update(status='completed',training_seed=args.seed,wall_seconds=time.perf_counter()-started,
        parameters_fixed_before_test=True,torch_version=torch.__version__,test_tuning=False)
    (root/'result.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (root/'status.json').write_text('{"status":"completed"}\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':
    main()
