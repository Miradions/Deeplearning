"""Preserve the eight completed ablation branches and their final pose outcomes."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents.common import REPO_ROOT, write_json
from agents.evaluate import evaluate_run
from scripts.plot_results import export_figures


def main():
    sources=[]
    for kind,job in [('entropy',62735412),('precision',62737055)]:
        for index in range(4):
            log=REPO_ROOT/f'{kind}-compare-{job}_{index}.out'
            run=Path(next(x.split('=',1)[1].strip() for x in log.read_text().splitlines() if x.startswith('RUN_DIR=')))
            summary=json.loads((run/'summary.json').read_text())
            if summary['status']!='complete':raise ValueError(f'Incomplete source: {run}')
            sources.append((kind,job,index,log,run))
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=REPO_ROOT/'results'/f'controlled-comparisons-{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for kind,job,index,log,run in sources:
        target=out/f'{kind}-branch{index}'
        target.mkdir()
        for pattern in ['config.yaml','summary.json','metadata.json','eval_set.json','eval_log.csv',
                        'progress.csv','best_eval.json','*monitor.csv']:
            for source in run.glob(pattern):shutil.copy2(source,target/source.name)
        shutil.copy2(log,target/'slurm.out')
        err=log.with_suffix('.err')
        if err.exists():shutil.copy2(err,target/'slurm.err')
        evaluate_run(run,output=target/'final-validation.json')
        manifest.append(dict(experiment=kind,index=index,job=job,source_run=str(run),
                             final_model_sha256=hashlib.sha256((run/'final_model.zip').read_bytes()).hexdigest(),
                             normalizer_sha256=hashlib.sha256((run/'vecnormalize.pkl').read_bytes()).hexdigest()))
    write_json(out/'manifest.json',manifest)
    export_figures(out,out/'figures')
    print(f'ARCHIVE_DIR={out}',flush=True)


if __name__=='__main__':main()
