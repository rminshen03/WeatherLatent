"""Per-region world training, calibration and full mechanism/diagnostic replay."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def done(path,smoke=False):
    return path.exists() and json.loads(path.read_text()).get('status') in (['completed','completed_smoke'] if smoke else ['completed'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-config',default='configs/revision/external_suite_v1.json');p.add_argument('--dataset',required=True);p.add_argument('--gpu',type=int,required=True);args=p.parse_args()
    suite=json.loads(Path(args.suite_config).read_text());config=suite['datasets'][args.dataset];dc=json.loads(Path(config).read_text())
    root=Path(suite['output'])/args.dataset;logs=root/'world_logs';logs.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH='.',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(command,name):
        print(args.dataset,name,'started',flush=True)
        with (logs/f'{name}.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
        print(args.dataset,name,'completed',flush=True)
    try:
        command=['.venv/bin/python','scripts/train_external_rssm.py','--suite-config',args.suite_config,'--dataset',args.dataset,'--device',f'cuda:{args.gpu}']
        if not done(root/'world/result.json'):
            if not done(root/'world_smoke/result.json',True):run(command+['--smoke'],'core_smoke')
            run(command,'core_train')
        if not done(Path(dc['output'])/'pilot/world/ordinary_calibration/result.json'):
            run(['.venv/bin/python','scripts/calibrate_paper_baseline.py','--config',config,'--model','world'],'core_calibration')
        if not done(root/'strong_cache/result.json'):run(['.venv/bin/python','scripts/cache_external_adapters.py','--suite-config',args.suite_config,'--dataset',args.dataset],'cache_adapters')
        protocol=str(Path(suite.get('generated_config_dir',str(Path(args.suite_config).with_suffix(''))))/f'{args.dataset}_controls.json')
        command=['.venv/bin/python','scripts/run_discriminating_controls.py','--config',protocol]
        if not done(root/'mechanisms/pilot/full/result.json'):
            if not done(root/'mechanisms/smoke/full/result.json',True):run(command+['--smoke'],'mechanisms_smoke')
            run(command,'mechanisms_full')
        (root/'world_pipeline_status.json').write_text('{"status":"completed"}\n')
    except Exception as error:
        (root/'world_pipeline_status.json').write_text(json.dumps(dict(status='failed',error=str(error)))+'\n');raise


if __name__=='__main__':main()
