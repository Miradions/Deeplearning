"""One declared final comparison, after the eight flatness branches finish."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents.common import REPO_ROOT, load_config, write_json
from agents.evaluate import evaluate_run


def main(job):
    sources=[]
    for index in range(8):
        log=REPO_ROOT/f'flatness-compare-{job}_{index}.out'
        run=Path(next(x.split('=',1)[1].strip() for x in log.read_text().splitlines() if x.startswith('RUN_DIR=')))
        if json.loads((run/'summary.json').read_text())['status']!='complete':
            raise ValueError(f'Branch {index} did not complete')
        cfg=load_config(run/'config.yaml')
        expected=.5 if index%2 else 0.
        if cfg['env'].get('carry_flatness_weight',0.)!=expected:
            raise ValueError(f'Wrong reward branch {index}')
        sources.append(run)
    output=REPO_ROOT/'results'/f'flatness-final-{job}'
    if output.exists():raise ValueError(f'Refusing to overwrite {output}')
    pose_path=REPO_ROOT/'project-files/evaluation/flatness_final_200_v1.json'
    if not pose_path.exists():
        subprocess.run([sys.executable,str(REPO_ROOT/'project-files/scripts/make_eval_set.py'),
                        '--name','flatness_final_200_v1','--seed','20261124','--n','200',
                        '--jitter-x','.04','--jitter-y','.04','--yaw','0'],check=True)
    generator=json.loads(pose_path.read_text())['generator']
    for key,value in dict(seed=20261124,n=200,jitter_x=.04,jitter_y=.04,yaw_half_range_rad=0.).items():
        if generator[key]!=value:raise ValueError('Final pose set differs from declared protocol')
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    for index,run in enumerate(sources):
        print(f'=== FINAL BRANCH {index} ===',flush=True)
        result=evaluate_run(run,eval_set=pose_path,output=output/f'branch{index}.json')
        records.append(dict(index=index,source_seed=0 if index<4 else 2,
                            continuation_seed=100+(index%4)//2,
                            branch='trial' if index%2 else 'control',
                            run=str(run),success_rate=result['summary']['success_rate']))
    for source_job,seed in [(62733307,0),(62733308,2)]:
        log=REPO_ROOT/f'slurm-aloha-ppo-{source_job}_{seed}.out'
        run=Path(next(x.split('=',1)[1].strip() for x in log.read_text().splitlines() if x.startswith('RUN_DIR=')))
        evaluate_run(run,best=True,eval_set=pose_path,output=output/f'source-seed{seed}.json')
    write_json(output/'summary.json',records)
    print(f'FINAL_RESULTS={output}',flush=True)


if __name__=='__main__':
    if len(sys.argv)!=2 or not sys.argv[1].isdigit():raise SystemExit('Pass the completed flatness array job number')
    main(sys.argv[1])
