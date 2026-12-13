"""Regression and synthetic integration checks for the actor LR ramp experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

PROJECT_FILES = Path(__file__).resolve().parents[1]
ROOT = PROJECT_FILES.parent
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_FILES))
sys.path.insert(0, str(TESTS))

from agents.train_ppo_from_bc import BCRegularizedPPO  # noqa: E402
from scripts.analyze_actor_lr_ramp400 import analyze, EVAL_STEPS  # noqa: E402
from scripts.collect_actor_lr_ramp400_provenance import collect  # noqa: E402
from scripts.analyze_sustained_bc_yaw_failures import analyze as analyze_yaw_failures  # noqa: E402
from scripts.validate_actor_lr_ramp400_eval_sets import EXPECTED, RANGES, validate as validate_sets  # noqa: E402
from scripts.validate_actor_lr_ramp400_inputs import validate_training_inputs, validate_evaluation_inputs  # noqa: E402
from test_sustained_bc_experiment import _eval_set  # noqa: E402


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ActorLRRamp400ExperimentTests(unittest.TestCase):
    def test_retrospective_failure_yaw_alignment_and_terminal_data_limits(self):
        report = analyze_yaw_failures(
            ROOT / 'results/sustained-bc-locked-test-63006617',
            ROOT / 'project-files/evaluation/stack_test_both_sustained_bc_v1.json')
        bins = report['by_absolute_yaw_bin']
        self.assertEqual(report['seed_episode_failures'], 34)
        self.assertEqual(report['unique_pose_indices_failed_by_at_least_one_seed'], 32)
        self.assertEqual([bins[key]['failures'] for key in ('0-15deg', '15-30deg', '30-45deg')], [20, 10, 4])
        self.assertEqual(bins['0-15deg']['maximum_stage_counts_among_failures'], {'2': 18, '3': 2})
        self.assertEqual(bins['15-30deg']['maximum_stage_counts_among_failures'], {'2': 8, '3': 2})
        self.assertEqual(bins['30-45deg']['maximum_stage_counts_among_failures'], {'2': 4})
        self.assertIn('tilt_threshold_pass', report['terminal_predicates']['unavailable'])

    def test_lr_ramp_exact_sequence_and_constant_sustained_bc(self):
        from types import SimpleNamespace
        model = SimpleNamespace(rollouts_trained=99, critic_warmup_rollouts=100,
                                actor_lr_ramp_rollouts=400, bc_coef=1.0, bc_decay=1.0)
        self.assertEqual(BCRegularizedPPO.actor_lr_scale(model), 0.0)
        values = []
        for trained in range(100, 500):
            model.rollouts_trained = trained
            values.append(BCRegularizedPPO.actor_lr_scale(model))
            self.assertEqual(BCRegularizedPPO.current_bc_coef(model), 1.0)
        self.assertEqual(values[0], 1 / 400)
        self.assertEqual(values[-1], 1.0)
        self.assertEqual(values, [(i + 1) / 400 for i in range(400)])
        self.assertEqual(100 * 2048, 204_800)
        self.assertEqual((100 + 400) * 2048, 1_024_000)

    def _fixture(self, root: Path):
        from test_sustained_bc_experiment import SustainedBCExperimentTests
        helper = SustainedBCExperimentTests()
        source_runs = helper._tracked_source_fixture(root)
        eval_dir = root / 'project-files' / 'evaluation'
        for role, (filename, seed, count) in EXPECTED.items():
            payload = _eval_set(filename.removesuffix('.json'), seed, count,
                                __import__('numpy').random.default_rng(seed))
            # Generator metadata follows the experiment's reserved geometry.
            payload['generator'] = {'seed': seed, 'n': count, **RANGES}
            (eval_dir / filename).write_text(json.dumps(payload), encoding='utf-8')
        subprocess.run(['git', '-C', str(root), 'add',
                        'project-files/evaluation/' + EXPECTED['development'][0],
                        'project-files/evaluation/' + EXPECTED['test'][0]], check=True)
        subprocess.run(['git', '-C', str(root), 'commit', '-qm', 'Add actor ramp pose fixtures'], check=True)

        sources = {}
        for seed, (bc, old_run) in source_runs.items():
            bc_metadata_path = bc / 'metadata.json'
            bc_metadata = json.loads(bc_metadata_path.read_text(encoding='utf-8'))
            bc_metadata['dataset_collection_transitions'] = 4
            bc_metadata_path.write_text(json.dumps(bc_metadata), encoding='utf-8')
            control = root / f'sustained-control-{seed}'
            shutil.copytree(old_run, control)
            old_metadata = json.loads((control / 'metadata.json').read_text(encoding='utf-8'))
            old_metadata['source_run'] = str(bc)
            old_metadata['config'] = self._ppo_config(bc, seed)
            old_metadata['dataset'] = bc_metadata['dataset']
            old_metadata['dataset_collection_transitions'] = 4
            old_metadata['initial_reproduces_student'] = True
            old_metadata['finetune'] = {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                                        'actor_lr_ramp_rollouts': 100, 'bc_coef': 1.0,
                                        'bc_decay': 1.0, 'bc_batch_size': 256,
                                        'normalizer': 'student normalizer reused and frozen (no running updates during PPO)'}
            old_metadata['eval_sha256'] = _sha(bc / 'eval_set.json')
            (control / 'metadata.json').write_text(json.dumps(old_metadata), encoding='utf-8')
            (control / 'config.yaml').write_text(yaml.safe_dump(self._ppo_config(bc, seed)), encoding='utf-8')
            shutil.copyfile(bc / 'eval_set.json', control / 'eval_set.json')
            (control / 'summary.json').write_text(json.dumps({
                'method': 'ppo_from_bc', 'status': 'complete', 'timesteps': 5_120_000,
                'requested_timesteps': 5_120_000,
            }), encoding='utf-8')
            self._write_curve(control / 'eval_log.csv', recovery=1_400_000, early=0.0)
            (control / 'progress.csv').write_text('fixture\n', encoding='utf-8')
            (root / f'ppo-sustained-bc-63006616_{seed}.out').write_text(
                f'SUSTAINED_BC seed={seed} source_bc={bc} matched_decay_baseline=unused\n'
                f'RUN_DIR={control}\n', encoding='utf-8')
            sources[seed] = (bc, control)
        return sources

    @staticmethod
    def _ppo_config(bc: Path, seed: int):
        config = yaml.safe_load((bc / 'config.yaml').read_text(encoding='utf-8'))
        config['name'] = 'ppo_from_bc_' + str(config.get('name', 'stack'))
        config.setdefault('train', {})['total_timesteps'] = 5_120_000
        config['train']['seeds'] = [seed]
        config.setdefault('eval', {})['path'] = str(bc / 'eval_set.json')
        return config

    @staticmethod
    def _write_curve(path: Path, recovery: int, early: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['timesteps', 'success_rate', 'episodes'])
            writer.writeheader()
            for step in EVAL_STEPS:
                rate = 0.0
                if 204_800 <= step <= 614_400:
                    rate = early
                if step >= recovery:
                    rate = 0.8
                writer.writerow({'timesteps': step, 'success_rate': rate, 'episodes': 50})

    @staticmethod
    def _candidate(root: Path, seed: int, bc: Path, job: str, early=0.2,
                   recovery=1_000_000) -> Path:
        run = root / f'candidate-{seed}'
        run.mkdir()
        for name in ('final_model.zip', 'vecnormalize.pkl'):
            (run / name).write_bytes(f'{name}-{seed}'.encode())
        shutil.copyfile(bc / 'eval_set.json', run / 'eval_set.json')
        (run / 'config.yaml').write_text(yaml.safe_dump(ActorLRRamp400ExperimentTests._ppo_config(bc, seed)), encoding='utf-8')
        source_hashes = {name: _sha(bc / name) for name in ('final_model.zip', 'vecnormalize.pkl', 'config.yaml')}
        (run / 'metadata.json').write_text(json.dumps({
            'method': 'ppo_from_bc', 'seed': seed, 'source_run': str(bc),
            'config': ActorLRRamp400ExperimentTests._ppo_config(bc, seed),
            'dataset': json.loads((bc / 'metadata.json').read_text(encoding='utf-8'))['dataset'],
            'dataset_collection_transitions': 4, 'initial_reproduces_student': True,
            'source_sha256': source_hashes, 'eval_sha256': _sha(bc / 'eval_set.json'),
            'finetune': {'init_std': 0.3, 'critic_warmup_rollouts': 100,
                         'actor_lr_ramp_rollouts': 400, 'bc_coef': 1.0,
                         'bc_decay': 1.0, 'bc_batch_size': 256,
                         'normalizer': 'student normalizer reused and frozen (no running updates during PPO)'},
        }), encoding='utf-8')
        (run / 'summary.json').write_text(json.dumps({
            'method': 'ppo_from_bc', 'status': 'complete', 'timesteps': 5_120_000,
            'requested_timesteps': 5_120_000,
        }), encoding='utf-8')
        ActorLRRamp400ExperimentTests._write_curve(run / 'eval_log.csv', recovery, early)
        (run / 'progress.csv').write_text('fixture\n', encoding='utf-8')
        (root / f'ppo-actor-lr-ramp400-{job}_{seed}.out').write_text(f'RUN_DIR={run}\n', encoding='utf-8')
        return run

    def test_reserved_sets_validate_seed_geometry_count_and_disjointness(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            dev_name, dev_seed, dev_n = EXPECTED['development']
            test_name, test_seed, test_n = EXPECTED['test']
            import numpy as np
            for name, seed, n in ((dev_name, dev_seed, dev_n), (test_name, test_seed, test_n)):
                data = _eval_set(name.removesuffix('.json'), seed, n, np.random.default_rng(seed))
                data['generator'] = {'seed': seed, 'n': n, **RANGES}
                (folder / name).write_text(json.dumps(data), encoding='utf-8')
            self.assertEqual(validate_sets(folder / dev_name, folder / test_name),
                             {'development': 50, 'test': 200})

    def test_all_seed_lineage_validation_and_realistic_launcher_initialization(self):
        bash = shutil.which('bash')
        self.assertIsNotNone(bash, 'bash is required for launcher fixture tests')
        with tempfile.TemporaryDirectory(prefix='actor-lr-ramp400-fixture-') as tmp:
            root = Path(tmp)
            sources = self._fixture(root)
            report = validate_training_inputs(root)
            self.assertEqual(set(report), {'0', '1', '2'})
            job = '765432'
            candidate_runs = {}
            for seed, (bc, _) in sources.items():
                candidate_runs[seed] = self._candidate(root, seed, bc, job)
            evaluated = validate_evaluation_inputs(root, job)
            self.assertEqual(set(evaluated), {'0', '1', '2'})
            train_path = ROOT / 'train-ppo-actor-lr-ramp400.slurm'
            for seed in range(3):
                env = dict(os.environ, SLURM_SUBMIT_DIR=str(root), SLURM_ARRAY_TASK_ID=str(seed),
                           ACTOR_LR_RAMP400_INIT_ONLY='1')
                result = subprocess.run([bash, str(train_path)], cwd=ROOT, env=env,
                                         text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f'ACTOR_LR_RAMP400_TRAIN_LAUNCH_INIT=PASS seed={seed}', result.stdout)
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(root), ACTOR_LR_RAMP400_INIT_ONLY='1')
            result = subprocess.run([bash, str(ROOT / 'evaluate-actor-lr-ramp400.slurm'), job],
                                    cwd=ROOT, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('policies=6', result.stdout)

    def test_final_paired_analysis_uses_registered_decision_rules_and_exact_times(self):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='actor-lr-analysis-') as tmp:
            root = Path(tmp)
            pose_dir = root / 'poses'
            pose_dir.mkdir()
            test_name, test_seed, test_n = EXPECTED['test']
            dev_name, dev_seed, dev_n = EXPECTED['development']
            for name, seed, n in ((test_name, test_seed, test_n), (dev_name, dev_seed, dev_n)):
                data = _eval_set(name.removesuffix('.json'), seed, n, np.random.default_rng(seed))
                (pose_dir / name).write_text(json.dumps(data), encoding='utf-8')
            test_set = pose_dir / test_name
            dev_set = pose_dir / dev_name
            runs, curves = [], []
            for seed in range(3):
                for arm in ('ramp400', 'sustained'):
                    run = root / f'{arm}-{seed}'
                    run.mkdir()
                    curves.append((f'{arm}_s{seed}', run))
                    runs.append((f'{arm}_s{seed}', run))
                    self._write_curve(run / 'eval_log.csv',
                                      recovery=1_000_000 if arm == 'ramp400' else 1_400_000,
                                      early=0.2 if arm == 'ramp400' else 0.0)
            def write_eval_archive(folder, eval_path):
                folder.mkdir()
                labels = {}
                for label, _ in runs:
                    successes = 170 if label.startswith('ramp400') else 160
                    payload = {'eval_set': str(eval_path.resolve()),
                               'episodes': [{'success': i < successes} for i in range(200)]}
                    (folder / f'{label}.json').write_text(json.dumps(payload), encoding='utf-8')
                    labels[label] = {'successes': successes, 'rate': successes / 200}
                (folder / 'summary.json').write_text(json.dumps({
                    'eval_set_sha256': _sha(eval_path), 'checkpoint': 'final', 'episodes': 200,
                    'runs': labels,
                }), encoding='utf-8')
            locked, development = root / 'locked', root / 'development'
            write_eval_archive(locked, test_set)
            write_eval_archive(development, dev_set)
            report = analyze(locked, test_set, development, dev_set, curves)
            self.assertTrue(report['criteria']['initial_collapse']['material_reduction_pass'])
            self.assertTrue(report['criteria']['recovery']['faster_recovery_pass'])
            self.assertTrue(report['criteria']['training_stability']['stability_pass'])
            self.assertTrue(report['criteria']['final_performance_retention']['retention_pass'])
            self.assertTrue(report['supported_for_adoption'])
            broken = runs[0][1] / 'eval_log.csv'
            with broken.open('a', encoding='utf-8') as handle:
                handle.write('5120001,1.0,50\n')
            with self.assertRaisesRegex(ValueError, 'absolute 50k schedule'):
                analyze(locked, test_set, development, dev_set, curves)

    def test_provenance_collection_is_read_only_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory(prefix='actor-lr-hashes-') as tmp:
            root = Path(tmp)
            manifest = {'manifest': 'fixture', 'runs': []}
            for seed in range(3):
                for role, pattern in (
                    ('bc_source', 'stack-bc-62909315_{seed}.out'),
                    ('matched_sustained_bc_comparator', 'ppo-sustained-bc-63006616_{seed}.out'),
                    ('matched_decay_control', 'ppo-both-yaw-62909317_{seed}.out'),
                ):
                    run = root / f'{role}-{seed}'
                    run.mkdir()
                    for name in ('final_model.zip', 'vecnormalize.pkl'):
                        (run / name).write_bytes(f'{role}-{seed}-{name}'.encode())
                    manifest['runs'].append({'role': role, 'seed': seed, 'run_dir': str(run), 'artifacts': []})
                    (root / pattern.format(seed=seed)).write_text(f'RUN_DIR={run}\n', encoding='utf-8')
            manifest_path = root / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            output = root / 'hash-report.json'
            before = {path: _sha(path) for path in root.glob('*/*') if path.is_file()}
            result = collect(manifest_path, output, repo_root=root)
            self.assertEqual(len(result['records']), 9)
            after = {path: _sha(path) for path in root.glob('*/*') if path.is_file() and path != output}
            self.assertEqual(before, after)
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
                collect(manifest_path, output, repo_root=root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
