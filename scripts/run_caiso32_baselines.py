"""Fill the four missing32-site baseline runs; reuse existing XGB/LSTM/world."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess


def main():
    config=Path('configs/revision/spatial_weather_v1/expanded_equal/suite.json')
    c=json.loads(config.read_text());c['baselines']=['xgboost','lstm','transformer','deepar','timexer','chronos2']
    config.write_text(json.dumps(c,indent=2)+'\n')
    root=Path('reports/revision/main_panel_v2');root.mkdir(parents=True,exist_ok=True)
    config_dir=Path('configs/revision/main_panel_v2');config_dir.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH='.',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def worker(item):
        gpu,model=item;one=dict(c,baselines=[model],output=str(root/'workers'/model))
        path=config_dir/f'{model}.json';path.write_text(json.dumps(one,indent=2)+'\n')
        print(model,'started',flush=True)
        with (root/f'{model}_worker.log').open('w') as f:
            proc=subprocess.run(['.venv/bin/python','scripts/run_external_baselines.py','--suite-config',str(path),'--dataset','caiso','--gpu',str(gpu)],env=env,stdout=f,stderr=subprocess.STDOUT)
        result=Path(one['output'])/'caiso/baselines/status.json'
        state=json.loads(result.read_text()) if result.exists() else dict(status='failed',returncode=proc.returncode)
        print(model,state['status'],flush=True)
        return model,state
    with concurrent.futures.ThreadPoolExecutor(4) as pool:states=dict(pool.map(worker,enumerate(['transformer','deepar','timexer','chronos2'])))
    status='completed' if all(s['status']=='completed' for s in states.values()) else 'failed'
    (root/'execution_status.json').write_text(json.dumps(dict(status=status,workers=states),indent=2)+'\n')
    if status!='completed':raise SystemExit(1)


if __name__=='__main__':main()
