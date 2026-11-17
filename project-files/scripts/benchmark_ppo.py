"""Time complete PPO collection and optimization, not simulation alone.

This is a timing experiment, not an equal-learning-performance claim.
"""
import argparse
import datetime as dt
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents.common import available_cpus,collect_versions,load_config,make_env_fn,make_stack_config,write_json
from agents.train_ppo import repo_path,source_files


class TimedPPO(PPO):
    def synchronize(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    def collect_rollouts(self,*args,**kwargs):
        self.synchronize()
        began=time.perf_counter()
        try:return super().collect_rollouts(*args,**kwargs)
        finally:
            self.synchronize()
            self.collection_seconds+=time.perf_counter()-began

    def train(self):
        self.synchronize()
        began=time.perf_counter()
        try:return super().train()
        finally:
            self.synchronize()
            self.optimization_seconds+=time.perf_counter()-began


def benchmark(config_path,workers,steps,rollout_size,repeats,output,init_from=None,epochs=10,devices=('cpu',)):
    if min(steps,rollout_size,repeats,epochs,*workers)<=0 or steps%rollout_size:
        raise ValueError('Positive settings required; steps must be a multiple of rollout-size')
    if max(workers)>available_cpus():raise ValueError('Workers exceed available CPU affinity')
    if any(rollout_size%n or rollout_size//n<2 for n in workers):
        raise ValueError('Rollout size must divide evenly among workers with >=2 steps each')
    if any(device not in ('cpu','cuda') for device in devices):raise ValueError('Use cpu or cuda')
    if 'cuda' in devices and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable: refusing a silent CPU fallback')
    output=repo_path(output)
    if output.exists():raise ValueError(f'Refusing to overwrite {output}')
    config=load_config(repo_path(config_path))
    cfg=make_stack_config(config['env'])
    source=repo_path(init_from) if init_from else None
    model_path=stats_path=None
    if source:model_path,stats_path=source_files(source,transfer=True,checkpoint_steps=None)
    torch.set_num_threads(1)
    results=[]
    try:
        for repeat in range(repeats):
            # Reverse ordering on alternating repeats to reduce consistent order bias.
            cases=[(n,device) for n in workers for device in devices]
            for count,device in (cases if repeat%2==0 else list(reversed(cases))):
                began=time.perf_counter();vec=model=None
                try:
                    vec=SubprocVecEnv([make_env_fn(cfg) for _ in range(count)],start_method='spawn')
                    vec=(VecNormalize.load(str(stats_path),vec) if stats_path else
                         VecNormalize(vec,gamma=config['ppo'].get('gamma',.99),**config['normalize']))
                    vec.training=True
                    vec.seed(repeat)
                    options=dict(config['ppo'])
                    # Hold aggregate rollout and optimizer workload fixed. Disable
                    # target-KL early stop for this timing workload only.
                    options.update(n_steps=rollout_size//count,batch_size=min(256,rollout_size),
                                   n_epochs=epochs,target_kl=None)
                    model=TimedPPO('MlpPolicy',vec,device=device,seed=repeat,verbose=0,**options)
                    if model_path:
                        old=PPO.load(str(model_path),device='cpu')
                        model.policy.load_state_dict(old.policy.state_dict());del old
                    model.set_logger(configure(folder=None,format_strings=[]))
                    model.collection_seconds=model.optimization_seconds=0.
                    model.synchronize()
                    setup=time.perf_counter()-began
                    learn_start=time.perf_counter()
                    model.learn(total_timesteps=steps,log_interval=None)
                    model.synchronize()
                    learn=time.perf_counter()-learn_start
                    results.append(dict(repeat=repeat,workers=count,device=str(model.device),n_steps=options['n_steps'],
                        actual_transitions=model.num_timesteps,setup_seconds=setup,
                        learning_seconds=learn,collection_seconds=model.collection_seconds,
                        optimization_seconds=model.optimization_seconds,
                        learning_transitions_per_second=model.num_timesteps/learn,
                        setup_plus_learning_seconds=setup+learn))
                    print(results[-1],flush=True)
                finally:
                    if vec is not None:vec.close()
                    if model is not None:model.logger.close()
    finally:
        write_json(output,dict(kind='ppo_runtime',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            versions=collect_versions(),source_run=str(source) if source else None,
            requested_devices=list(devices),
            cuda_device_name=torch.cuda.get_device_name(0) if 'cuda' in devices else None,
            source_checkpoint=str(model_path) if model_path else None,config=config,
            aggregate_rollout_size=rollout_size,total_transitions_per_run=steps,epochs=epochs,
            target_kl_for_timing=None,results=results,
            caveats=['Collection includes policy inference, IPC, normalization and GAE, not just physics.',
                     'Optimization includes minibatches and PPO logging computations.',
                     'No validation, checkpoint IO or video inside learn timing.',
                     'Equal aggregate rollout size changes per-environment trajectory length and GAE boundaries.',
                     'Timing does not establish equal sample efficiency or learned quality.',
                     'All runs share one allocation; billed cores exceed active workers in smaller cases.']))
    for count in workers:
        for device in devices:
            rows=[r for r in results if r['workers']==count and r['device'].split(':')[0]==device]
            print(f'MEAN workers={count} device={device} transitions/s={np.mean([r["learning_transitions_per_second"] for r in rows]):.1f}',flush=True)
    print(f'BENCHMARK_JSON={output}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('project-files/configs/stack_shaped.yaml'))
    p.add_argument('--init-from',type=Path)
    p.add_argument('--workers',type=int,nargs='+',default=[4,16])
    p.add_argument('--steps',type=int,default=65536)
    p.add_argument('--rollout-size',type=int,default=2048)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--devices',nargs='+',choices=['cpu','cuda'],default=['cpu'])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    benchmark(a.config,a.workers,a.steps,a.rollout_size,a.repeats,a.output,a.init_from,a.epochs,a.devices)
