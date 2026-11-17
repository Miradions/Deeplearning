"""Build the confirmed comparison/HPC evidence package without loading models."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'results/controlled-comparisons-20261117T172139354359Z'
FLATNESS = ROOT / 'results/flatness-final-62737746'
OUTPUT = ROOT / 'results/analysis-20261117'
BLUE, ORANGE, TEAL, PURPLE = '#176B9A', '#C65E24', '#23866A', '#855799'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fraction(payload):
    episodes = payload['episodes']
    count = sum(bool(row['success']) for row in episodes)
    assert abs(count / len(episodes) - payload['summary']['success_rate']) < 1e-10
    return count, len(episodes)


def paired(a, b):
    assert len(a['episodes']) == len(b['episodes'])
    # The same evaluation set/order is an essential requirement for discordance.
    for x, y in zip(a['episodes'], b['episodes']):
        assert x['start_xy'] == y['start_xy']
    return (
        sum(not x['success'] and y['success'] for x,y in zip(a['episodes'],b['episodes'])),
        sum(x['success'] and not y['success'] for x,y in zip(a['episodes'],b['episodes'])),
    )


def save(fig, stem):
    for suffix in ('png','svg'):
        fig.savefig(OUTPUT / f'{stem}.{suffix}', dpi=240, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def comparisons():
    rows=[]
    inputs=[]
    for experiment in ('entropy','precision'):
        for index, source_seed in [(0,0),(2,2)]:
            directories=[ARCHIVE/f'{experiment}-branch{i}' for i in (index,index+1)]
            a,b=[read(p/'final-validation.json') for p in directories]
            m0,m1=[read(p/'metadata.json') for p in directories]
            assert m0['source_model']==m1['source_model']
            assert m0['eval_sha256']==m1['eval_sha256']
            ac,n=fraction(a);bc,_=fraction(b);gain,loss=paired(a,b)
            rows.append(dict(experiment=experiment,source_seed=source_seed,
                continuation_seed=source_seed,control_successes=ac,trial_successes=bc,
                poses=n,delta_percentage_points=100*(bc-ac)/n,
                trial_gain_poses=gain,trial_loss_poses=loss,
                evaluation_role='reused validation',checkpoint='final',
                control_index=index,trial_index=index+1))
            for directory in directories:
                inputs.extend(directory/name for name in
                              ('final-validation.json','metadata.json','config.yaml','eval_log.csv'))
    for index in (0,2,4,6):
        a,b=[read(FLATNESS/f'branch{i}.json') for i in (index,index+1)]
        ac,n=fraction(a);bc,_=fraction(b);gain,loss=paired(a,b)
        rows.append(dict(experiment='flatness',source_seed=0 if index<4 else 2,
            continuation_seed=100+(index%4)//2,control_successes=ac,trial_successes=bc,
            poses=n,delta_percentage_points=100*(bc-ac)/n,
            trial_gain_poses=gain,trial_loss_poses=loss,
            evaluation_role='reserved final comparison; now inspected',checkpoint='final',
            control_index=index,trial_index=index+1))
        inputs.extend(FLATNESS/f'branch{i}.json' for i in (index,index+1))
    inputs += [FLATNESS/'summary.json',FLATNESS/'source-seed0.json',FLATNESS/'source-seed2.json']
    # The controls rerun the same deterministic protocol; preserve them, do not
    # count them as additional independent learning seeds.
    repeated=[]
    for index in (0,2):
        a=read(ARCHIVE/f'entropy-branch{index}/final-validation.json')
        b=read(ARCHIVE/f'precision-branch{index}/final-validation.json')
        same=all(x['success']==y['success'] and abs(x['return']-y['return'])<1e-9
                 for x,y in zip(a['episodes'],b['episodes']))
        assert same
        repeated.append(dict(source_seed=index,identical_success_and_return_per_pose=same))
    return rows,inputs,repeated


def plot_comparisons(rows):
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.6),sharey=True)
    for ax,experiment,title,trial_label in zip(axes,('entropy','precision','flatness'),
            ('Entropy removal','Smaller movement increment','Carry-flatness shaping'),
            ('Entropy 0','0.5 cm','Flatness weight 0.5')):
        group=[r for r in rows if r['experiment']==experiment]
        for r in group:
            color=BLUE if r['source_seed']==0 else TEAL
            style='--' if r['continuation_seed']==101 else '-'
            ys=[r['control_successes']/r['poses'],r['trial_successes']/r['poses']]
            label=f"Source {r['source_seed']}"
            if experiment=='flatness':
                label+=f", c{r['continuation_seed']}: {100*ys[0]:g} → {100*ys[1]:g}%"
            ax.plot([0,1],ys,color=color,linestyle=style,marker='o',lw=2.2,ms=6,label=label)
            for x,y in ([] if experiment=='flatness' else zip((0,1),ys)):
                ax.annotate(f'{100*y:g}%',(x,y),xytext=(-7 if x==0 else 7,0),
                            textcoords='offset points',ha='right' if x==0 else 'left',
                            va='center',fontsize=9,color=color)
        ax.set_title(title,fontweight='bold',loc='left',pad=28)
        role='50 reused validation poses' if experiment!='flatness' else '200 reserved comparison poses'
        ax.text(0,1.03,role,transform=ax.transAxes,fontsize=9,color='#536374')
        ax.set_xticks([0,1],['Matched control',trial_label]);ax.set_xlim(-.18,1.18)
        ax.set_ylim(.35,1.02);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y',color='#E1E6EB',lw=.7);ax.set_axisbelow(True)
        ax.legend(loc='lower left',fontsize=8,frameon=False)
    axes[0].set_ylabel('Final deterministic stacking success')
    fig.suptitle('Single-change comparisons: no consistent benefit from the tested interventions',
                 x=.06,ha='left',fontsize=15,fontweight='bold',y=1.08)
    fig.text(.06,-.04,'Each line is a matched pair, not a new independent source policy. '
             'Flatness continuations are nested within two selected sources. No significance claim.',
             fontsize=9,color='#536374')
    fig.subplots_adjust(wspace=.22)
    save(fig,'paired_success_comparisons')


def plot_learning_curves():
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.2),sharex=True,sharey=True)
    for row,experiment in enumerate(('entropy','precision')):
        for col,source_seed in enumerate((0,2)):
            ax=axes[row,col];index=0 if source_seed==0 else 2
            for offset,color,label in [(0,BLUE,'Control'),(1,ORANGE,'Entropy 0' if experiment=='entropy' else '0.5 cm increment')]:
                with (ARCHIVE/f'{experiment}-branch{index+offset}'/'eval_log.csv').open(newline='') as f:
                    records=list(csv.DictReader(f))
                x=np.array([int(r['timesteps']) for r in records])/1e6
                y=np.array([float(r['success_rate']) for r in records])
                assert x[-1]==1.024
                ax.plot(x,y,color=color,lw=1.8,label=label)
                ax.scatter(x[-1],y[-1],color=color,s=25,zorder=3)
            ax.set_title(f"{'Entropy' if row==0 else 'Movement increment'} · source {source_seed}",loc='left',fontweight='bold')
            ax.set_ylim(0,1.03);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.2)
            ax.legend(frameon=False,loc='lower right',fontsize=9)
    for ax in axes[-1]:ax.set_xlabel('Additional transitions in this run (millions)')
    for ax in axes[:,0]:ax.set_ylabel('Success on reused 50-pose validation set')
    fig.suptitle('Validation learning curves retain the unsuccessful experiments',x=.075,ha='left',fontsize=15,fontweight='bold',y=1.02)
    fig.text(.075,-.02,'Curves show individual runs; no across-seed uncertainty band. Prior curriculum interactions are excluded from the displayed counter.\n'
             'Repeated control runs reproduce the same outcomes and are not independent replications.',fontsize=9,color='#536374')
    fig.tight_layout();save(fig,'validation_learning_curves')


def hpc():
    sim_path=ROOT/'results/hpc/wice-62738229.json'
    ppo_path=ROOT/'results/hpc/ppo-runtime-62738393.json'
    sim,ppo=read(sim_path),read(ppo_path)
    rows=[]
    for kind,data,key in [('simulation',sim,'steps_per_second'),('ppo',ppo,'learning_transitions_per_second')]:
        for count in sorted({r['workers'] for r in data['results']}):
            values=[r[key] for r in data['results'] if r['workers']==count]
            rows.append(dict(kind=kind,workers=count,repeats=len(values),
                             mean_transitions_per_second=float(np.mean(values)),
                             sample_std_transitions_per_second=float(np.std(values,ddof=1))))
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.4))
    for ax,kind,title,color in zip(axes[:2],('simulation','ppo'),
            ('Simulation collection only','Complete timed PPO learning'),(BLUE,TEAL)):
        group=[r for r in rows if r['kind']==kind]
        x=np.arange(len(group));means=np.array([r['mean_transitions_per_second']/1000 for r in group])
        sd=np.array([r['sample_std_transitions_per_second']/1000 for r in group])
        ax.bar(x,means,color=color,width=.57,alpha=.85)
        ax.errorbar(x,means,yerr=sd,fmt='none',ecolor='#233142',capsize=4,lw=1.1)
        for n,r in enumerate(group):
            key='steps_per_second' if kind=='simulation' else 'learning_transitions_per_second'
            vals=[q[key]/1000 for q in (sim if kind=='simulation' else ppo)['results'] if q['workers']==r['workers']]
            ax.scatter(np.full(len(vals),n)+np.linspace(-.09,.09,len(vals)),vals,color='#233142',s=13,zorder=4)
            ax.text(n,means[n]+sd[n]+.22,f'{1000*means[n]:,.0f}',ha='center',fontsize=9)
        ax.set_xticks(x,[str(r['workers']) for r in group]);ax.set_xlabel('Simulation workers')
        ax.set_ylabel('Thousands of aggregate transitions / second');ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.set_ylim(0,max(means+sd)*1.23);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax=axes[2];counts=[4,16];bottom=np.zeros(2)
    for key,label,color in [('collection_seconds','Collection / inference',BLUE),('optimization_seconds','PPO optimization',ORANGE)]:
        vals=np.array([np.mean([r[key] for r in ppo['results'] if r['workers']==n]) for n in counts])
        ax.bar(np.arange(2),vals,bottom=bottom,color=color,width=.57,label=label)
        for j,v in enumerate(vals):ax.text(j,bottom[j]+v/2,f'{v:.1f}s',ha='center',va='center',color='white',fontsize=10)
        bottom+=vals
    ax.set_xticks([0,1],['4','16']);ax.set_xlabel('Simulation workers');ax.set_ylabel('Seconds / 65,536 transitions')
    ax.set_title('Where PPO learning time goes',loc='left',fontweight='bold',fontsize=11)
    ax.legend(frameon=False,fontsize=8);ax.set_ylim(0,43);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Measured CPU parallelism: faster collection, unchanged optimization time',x=.065,ha='left',fontsize=15,fontweight='bold',y=1.08)
    fig.text(.065,-.06,'Points: three timing repeats; bars: mean ± sample SD. Separate benchmark jobs/nodes; setup excluded.\n'
             'PPO uses matched 2,048-transition rollouts, different per-worker horizons, and no KL early stopping. Both jobs reserved 16 cores.',
             fontsize=9,color='#536374')
    fig.subplots_adjust(wspace=.42);save(fig,'hpc_scaling')
    return rows,[sim_path,ppo_path],sim,ppo


def table(rows):
    lines=['| Experiment | Source | Continuation | Control | Trial | Change (pp) | Gained / lost poses |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        n=r['poses'];a=r['control_successes'];b=r['trial_successes']
        lines.append(f"| {r['experiment']} | {r['source_seed']} | {r['continuation_seed']} | "
                     f"{a}/{n} ({100*a/n:g}%) | {b}/{n} ({100*b/n:g}%) | "
                     f"{r['delta_percentage_points']:+g} | {r['trial_gain_poses']} / {r['trial_loss_poses']} |")
    return '\n'.join(lines)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'})
    rows,inputs,repeated=comparisons()
    plot_comparisons(rows);plot_learning_curves();runtime,hpc_inputs,sim,ppo=hpc();inputs+=hpc_inputs
    with (OUTPUT/'paired_comparisons.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUTPUT/'hpc_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(runtime[0]));w.writeheader();w.writerows(runtime)
    manifest={'date':'2026-11-17','script':'project-files/scripts/build_evidence_report.py',
              'inputs':[{'path':str(p.relative_to(ROOT)).replace('\\','/'),
                         'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
              'repeated_control_checks':repeated,'no_models_loaded':True}
    (OUTPUT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    sm={r['workers']:r['mean_transitions_per_second'] for r in runtime if r['kind']=='simulation'}
    pm={r['workers']:r['mean_transitions_per_second'] for r in runtime if r['kind']=='ppo'}
    sources={seed:fraction(read(FLATNESS/f'source-seed{seed}.json')) for seed in (0,2)}
    report=f'''# Confirmed evidence: stacking interventions and CPU scaling

Consolidated 17 November 2026 from committed JSON/CSV artifacts. GPU results have not yet been supplied (last shown pending), and latest CPU continuation results are not included. This report loads no model and makes no new performance measurement.

The current evidence favors retaining the original reward, entropy coefficient 0.01 and 1 cm maximum movement increment as the baseline. Removing entropy and halving the increment lowered final success in both tested pairs. Bounded flatness shaping was mixed across four paired continuations; one strong branch is not evidence of a consistent method-level improvement.

## Final policy comparisons

{table(rows)}

The entropy and precision results use the **same 50 reused validation poses** and final checkpoints after 1,024,000 additional transitions per branch. The trials are entropy 0 versus 0.01 and 0.5 cm versus 1 cm maximum XYZ target increment. Each pair starts from matching selected best source weights/normalizer, uses matching seeds and fresh optimizers. These are selected source policies 0 and 2, not a full rerun of three independent curriculum seeds. Seed 1's previous stacking failure remains part of the study.

The flatness results use the **declared new 200-pose ±4 cm zero-yaw final comparison**, excluded from training callbacks and checkpoint selection. Four continuation pairs are nested within two selected source policies, with continuation seeds 100/101. The trial changes only bounded within-stage flatness credit (weight 0.5 versus zero). All final checkpoints receive the same evaluation poses in the same order. This set has now been examined and is no longer untouched for subsequent adaptive choices.

The source checkpoints scored {sources[0][0]}/200 ({100*sources[0][0]/200:g}%) and {sources[2][0]}/200 ({100*sources[2][0]/200:g}%) on that final set. Source 2's checkpoint here is the later 92%-validation KL-threshold source, not its older 94%-validation checkpoint.

"Gained / lost" counts are paired changes: trial succeeds where control fails / trial fails where control succeeds. They are descriptive, not a significance test. Equal success rates can conceal different solved poses. Do not pool all pose evaluations as independent training replications or infer a universal optimum from these selected runs. Successful-episode duration is conditional on success and can change because the successful subset changes.

![Paired final outcomes](paired_success_comparisons.png)

## Learning histories

![Validation learning curves](validation_learning_curves.png)

These individual curves retain negative outcomes and show only the additional run counter; prior curriculum interactions are not included on the x axis. Control outcomes for the entropy and precision runs reproduce the same per-pose success and return values (verified from saved final evaluations). They are preserved as separately executed artifacts, **not counted as additional independent sources**. There is no across-seed confidence band. Fluctuation and best-checkpoint selection must not be confused with systematic improvement. Final scores, not maxima, are used above.

Flatness training histories/configurations have not yet been copied into the local result package available to this report. Its final evaluations and per-pose outcomes are present; no missing learning curves have been reconstructed or invented. Raw returns should not be compared directly across reward designs.

## HPC measurements

| Workload | Workers | Mean transitions/s | Timing repeats |
|---|---:|---:|---:|
'''
    for r in runtime:report+=f"| {r['kind']} | {r['workers']} | {r['mean_transitions_per_second']:,.1f} | {r['repeats']} |\n"
    report+=f'''
Simulation-only speedup: 4 versus 1 workers **{sm[4]/sm[1]:.2f}×**; 16 versus 1 **{sm[16]/sm[1]:.2f}×**. Complete timed PPO: 16 versus 4 **{pm[16]/pm[4]:.2f}×**. The independent benchmark jobs ran on `{sim['versions']['hostname']}` and `{ppo['versions']['hostname']}`, so cross-panel throughput is not a paired same-host comparison.

![CPU scaling](hpc_scaling.png)

Simulation-only measurements use pregenerated random actions, no policy inference/rendering, a warm-up and 1,000 timed steps per worker; worker startup is separate. One worker uses DummyVecEnv and multiple workers use spawned SubprocVecEnv. Full PPO measures inference/collection, normalization, IPC, GAE and optimization, but excludes setup, validation, checkpoint writes and rendering from learning throughput. Each run has 65,536 transitions, aggregate rollout 2,048, batch 256, ten epochs, one Torch thread and target-KL stopping disabled for a fixed optimization workload. Four workers use 512 steps each, sixteen use 128: the GAE/trajectory boundaries change, so speed does not establish equal learning quality.

Collection falls from about 27.4 seconds to 9.8 seconds per PPO run; optimization remains about 7.0 seconds. Sixteen workers therefore accelerate collection, not the unchanged optimizer workload. Both measurements reserve a 16-core allocation even during smaller-worker cases. No direct four-core billing comparison or actual credit total is established. Timing points are three repeats, not independent training seeds. Metadata includes dirty Git states and package versions; a source commit alone does not fully reconstruct every uncommitted file at execution time.

CPU-versus-GPU performance remains **unmeasured in these saved inputs**. No GPU benefit, GPU disadvantage, or hardware optimum is claimed.

## What follows from this evidence

1. Preserve the original baseline and all negative/mixed branches; report the failed original seed as well as successful selected policies.
2. Review the currently submitted ±4 cm continuations against their actual sources and complete learning histories before another method change.
3. Separate the GPU/runtime decision from the learning-method decision. More throughput is not a solution to grasp alignment, tipping or recovery.
4. Freeze a complete stage/selection/budget protocol before an all-seed rerun; count ancestor interactions and record lineage.
5. If training plateaus, expert imitation followed by PPO can be evaluated as a **separate method**, not presented as pure PPO or assumed to generalize automatically.
6. Sparse-versus-shaped and direct-versus-curriculum equal-budget comparisons remain pending; these ablations do not replace them. Reserve a new untouched test only after locking a future protocol.

## Package provenance

- Entropy/precision archive: `results/controlled-comparisons-20261117T172139354359Z/`.
- Flatness final outcomes: `results/flatness-final-62737746/`.
- HPC: `results/hpc/wice-62738229.json`, `results/hpc/ppo-runtime-62738393.json`.
- `provenance.json` records exact input hashes; `paired_comparisons.csv` preserves all eight pair outcomes and discordance counts; `hpc_summary.csv` records descriptive timing summaries.
- PNG and SVG are provided for each figure; SVG text is editable. Figures contain descriptive estimates only and no unsupported significance annotations.
'''
    (OUTPUT/'report.md').write_text(report,encoding='utf-8')
    try:
        import markdown
        body=markdown.markdown(report,extensions=['tables','fenced_code'])
        css='body{font:16px/1.6 Segoe UI,Arial,sans-serif;color:#20364a;background:#eef2f5;margin:0}main{max-width:1100px;background:white;margin:35px auto;padding:45px 55px;border-top:7px solid #23866A}h1,h2{color:#174861}h2{margin-top:2em}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dae2e8;padding:9px;text-align:left}th{background:#edf4f6}code{font-size:.9em;overflow-wrap:anywhere}a{color:#176B9A}@media print{body{background:white}main{margin:0;padding:0;border:0}img{break-inside:avoid}}'
        (OUTPUT/'report.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Confirmed stacking and HPC evidence</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>',encoding='utf-8')
    except ImportError:
        pass
    print(f'Wrote evidence report and 3 PNG/SVG figure pairs to {OUTPUT}')


if __name__=='__main__':main()
