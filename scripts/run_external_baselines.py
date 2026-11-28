"""Resume-safe per-dataset worker for all selected baseline experiments."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def completed(path,smoke=False):
    if not path.exists():return False
    return json.loads(path.read_text()).get('status') in (['completed_smoke','completed'] if smoke else ['completed'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-config',default='configs/revision/external_suite_v1.json');p.add_argument('--dataset',required=True);p.add_argument('--gpu',type=int,required=True);args=p.parse_args()
    c=json.loads(Path(args.suite_config).read_text());config=c['datasets'][args.dataset];source=json.loads(Path(config).read_text())
    root=Path(c['output'])/args.dataset/'baselines';root.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH='.',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    failures=[]
    for model in c['baselines']:
        try:
            python='.venv-reference/bin/python' if model in ['deepar','tft'] else '.venv-chronos/bin/python' if model=='chronos2' else '.venv/bin/python'
            command=[python,'scripts/train_external_library_reference.py' if model in ['deepar','tft'] else 'scripts/train_paper_baseline.py','--config',config,'--model',model]
            command+=['--gpu',str(args.gpu)] if model in ['deepar','tft'] else ['--device','cpu' if model=='xgboost' else f'cuda:{args.gpu}']
            result=Path(source['output'])/'pilot'/model/'result.json'
            if not completed(result):
                smoke=Path(source['output'])/'smoke'/model/'result.json'
                if not completed(smoke,True):
                    with (root/f'{model}_smoke.log').open('w') as log:subprocess.run(command+['--smoke'],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
                with (root/f'{model}_train.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            calibration=Path(source['output'])/'pilot'/model/'ordinary_calibration/result.json'
            if not completed(calibration):
                with (root/f'{model}_score.log').open('w') as log:subprocess.run(['.venv/bin/python','scripts/calibrate_paper_baseline.py','--config',config,'--model',model],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            print(args.dataset,model,'completed',flush=True)
        except Exception as e:
            failures.append(dict(model=model,error=str(e)));print(args.dataset,model,'FAILED',str(e),flush=True)
        (root/'status.json').write_text(json.dumps(dict(status='running',failures=failures),indent=2)+'\n')
    (root/'status.json').write_text(json.dumps(dict(status='completed' if not failures else 'completed_with_failures',failures=failures),indent=2)+'\n')


if __name__=='__main__':main()
