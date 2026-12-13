"""Collect explicit pre-step expert action/state pairs; no learned policy is trained."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents.common import collect_versions,load_config,load_eval_set,make_stack_config,write_json
from agents.train_ppo import repo_path
from environments.stacking_env import StackingEnv,sample_start,split_start
from environments.scripted_policy import ScriptedStackPolicy


def collect(config_path,output_dir,episodes=200,seed=20261126,min_success_rate=1.0,
            exclude_pose_sets=()):
    if episodes<2:raise ValueError('At least two demonstration episodes required')
    if not 0<min_success_rate<=1:raise ValueError('min_success_rate must be in (0, 1]')
    config_path=repo_path(config_path)
    config=load_config(config_path)
    cfg=make_stack_config(config['env'])
    if cfg.task!='stack' or cfg.action_mode!='ee':raise ValueError('Stack/EE demonstrations required')
    validation=repo_path(config['eval']['path'])
    evaluation=load_eval_set(validation)
    random_target=any(cfg.target_xy_jitter)
    def as_start(p):
        # Compare starts as movable pose + target xy, so 7- and 9-value sets mix safely.
        m,t=split_start(cfg,p);return np.concatenate([m,t[:2]])
    excluded_poses=[*evaluation['poses'],evaluation['nominal_pose']]
    excluded_paths=[]
    for path in exclude_pose_sets:
        exclusion_path=repo_path(path)
        exclusion=load_eval_set(exclusion_path)
        excluded_poses.extend([*exclusion['poses'],exclusion['nominal_pose']])
        excluded_paths.append(exclusion_path)
    excluded=np.vstack([as_start(p) for p in excluded_poses])
    output=repo_path(output_dir)
    output.mkdir(parents=True,exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    (output/'development_set.json').write_bytes(validation.read_bytes())
    rng=np.random.default_rng(seed)
    poses=[]
    jx,jy=cfg.spawn_xy_jitter
    for _ in range(episodes):
        for attempt in range(10000):
            if random_target:
                pose=sample_start(cfg,rng);pose[[0,1,7,8]]=np.round(pose[[0,1,7,8]],5)
            else:
                x=round(cfg.movable_xyz[0]+rng.uniform(-jx,jx),5)
                y=round(cfg.movable_xyz[1]+rng.uniform(-jy,jy),5)
                yaw=rng.uniform(-cfg.spawn_yaw_jitter,cfg.spawn_yaw_jitter)
                pose=np.array([x,y,cfg.movable_xyz[2],np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
            existing=np.vstack([excluded,*[as_start(p) for p in poses]]) if poses else excluded
            if not np.any(np.all(np.isclose(existing,as_start(pose),atol=1e-7,rtol=0),axis=1)):
                poses.append(pose);break
        else:raise ValueError('Cannot generate enough distinct demonstration poses outside development set')
    obs_rows=[];action_rows=[];ids=[];phases=[];outcomes=[]
    began=time.perf_counter()
    env=StackingEnv(config=cfg)
    try:
        for episode,pose in enumerate(poses):
            expert=ScriptedStackPolicy(cfg)
            obs,_=env.reset(seed=seed+episode,options={'movable_pose':pose})
            start=len(obs_rows)
            for step in range(cfg.max_steps):
                phase=expert.phase
                action=expert.act(obs)
                if not env.action_space.contains(action):raise ValueError('Expert action out of bounds')
                # Save obs_t and action_t BEFORE stepping, never obs_(t+1).
                obs_rows.append(obs.copy());action_rows.append(action.copy())
                ids.append(episode);phases.append(phase)
                obs,reward,done,truncated,info=env.step(action)
                if done or truncated:break
            outcomes.append(dict(episode_id=episode,pose=pose,steps=step+1,
                                 success=bool(info['is_success']),expert_placement=expert.placement,
                                 start_row=start,end_row=len(obs_rows),
                                 failure=info.get('failure')))
            if episode%20==0 or episode==episodes-1:
                print(f'EXPERT episode={episode+1}/{episodes} success={info["is_success"]} '
                      f'steps={step+1} placement={expert.placement}',flush=True)
    finally:env.close()
    np.savez_compressed(output/'demonstrations.npz',
                        observations=np.asarray(obs_rows,dtype=np.float32),
                        actions=np.asarray(action_rows,dtype=np.float32),
                        episode_ids=np.asarray(ids,dtype=np.int32),
                        phases=np.asarray(phases,dtype='U16'))
    metadata=dict(method='scripted_expert_demonstrations',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  dataset_seed=seed,env_config=dataclasses.asdict(cfg),episodes=outcomes,
                  attempted_episodes=episodes,successful_episodes=sum(e['success'] for e in outcomes),
                  placed_episodes=sum(e['expert_placement']=='placed' for e in outcomes),
                  collection_transitions=len(obs_rows),wall_seconds=time.perf_counter()-began,
                  training_validation_reset_pose_overlap=False,pose_exclusion_atol=1e-7,
                  validation_path=str(validation),validation_sha256=hashlib.sha256(validation.read_bytes()).hexdigest(),
                  excluded_pose_sets=[{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                                      for path in excluded_paths],
                  dataset_sha256=hashlib.sha256((output/'demonstrations.npz').read_bytes()).hexdigest(),
                  source_config_path=str(config_path),
                  config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  saved_config_sha256=hashlib.sha256((output/'config.yaml').read_bytes()).hexdigest(),
                  versions=collect_versions(),
                  expert_source_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'environments/scripted_policy.py').read_bytes()).hexdigest(),
                  student_input_warning='Phase strings are diagnostic labels ONLY, not student observations.',
                  filtering='No episodes filtered; all attempted interactions count. BC must reject failed expert corpus.',
                  min_success_rate=min_success_rate,
                  usable_episodes=sum(e['success'] and e['expert_placement']=='placed' for e in outcomes))
    write_json(output/'metadata.json',metadata)
    print(f'DEMO_DIR={output}',flush=True)
    print(f'EXPERT_SUCCESSES={metadata["successful_episodes"]}/{episodes} '
          f'COLLECTION_TRANSITIONS={len(obs_rows)}',flush=True)
    print(f'USABLE_EPISODES={metadata["usable_episodes"]}/{episodes}',flush=True)
    if metadata['usable_episodes']<int(np.ceil(min_success_rate*episodes-1e-9)):
        raise RuntimeError('Expert corpus includes failures or drop branches: preserved for diagnosis; do not start BC')
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('project-files/configs/bc_stack4cm.yaml'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=200)
    p.add_argument('--seed',type=int,default=20261126)
    p.add_argument('--min-success-rate',type=float,default=1.0,
                   help='gate on usable (successful, placed) episodes; default requires all')
    p.add_argument('--exclude-pose-set',type=Path,action='append',default=[],
                   help='additional evaluation pose set to exclude from demonstration resets (repeatable)')
    a=p.parse_args();collect(a.config,a.output_dir,a.episodes,a.seed,a.min_success_rate,a.exclude_pose_set)
