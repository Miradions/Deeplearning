"""Engineering regressions; generated checkpoints are not research results."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.three_cube_recurrent import RecurrentController, RecurrentStackActor
from scripts import train_three_cube_recurrent as pilot
from scripts.evaluate_three_cubes import POSES, load_contexts


class RecurrentThreeCubeTests(unittest.TestCase):
    def test_checkpoint_roundtrip_and_memory_reset_preserve_actions(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        controller = RecurrentController(RecurrentStackActor(), np.zeros(51), np.ones(51))
        obs = np.linspace(-1, 1, 51).astype(np.float32)
        first = controller(obs)
        self.assertIsNotNone(controller.hidden)
        controller(obs)
        controller.reset()
        np.testing.assert_array_equal(controller(obs), first)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fixture.pt'
            controller.save(path)
            loaded = RecurrentController.load(path)
            np.testing.assert_array_equal(loaded(obs), first)
            np.testing.assert_array_equal(loaded.mean, controller.mean)
            np.testing.assert_array_equal(loaded.var, controller.var)

    def test_fixture_pipeline_trains_saves_and_scores_without_production_test_sets(self):
        fixture = load_contexts(POSES)[0]
        rows = [dict(copy.deepcopy(fixture), id=i) for i in range(22)]
        original_fit = pilot.fit

        def one_epoch(*args, **kwargs):
            args = list(args)
            args[3] = 1
            kwargs['snapshot_epochs'] = (1,)
            return original_fit(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sets = root / 'fixture-sets'
            sets.mkdir()
            for label in ('development', 'locked'):
                (sets / f'{label}.json').write_text(json.dumps({'contexts': [fixture]}))
            with mock.patch.object(pilot, 'SETS', sets), \
                    mock.patch.object(pilot, 'contexts', return_value=rows), \
                    mock.patch.object(pilot, 'fit', side_effect=one_epoch):
                pilot.run(root / 'run', root / 'results', workers=1,
                          demo_count=22, max_minutes=.001)
            summary = json.loads((root / 'results/summary.json').read_text())
            self.assertEqual(summary['status'], 'complete')
            self.assertEqual(summary['locked_test']['episodes'], 1)
            self.assertEqual(summary['completed_dagger_rounds'], 0)
            model = RecurrentController.load(root / 'run/final_model.pt')
            self.assertTrue((root / 'run/round0-epoch1.pt').is_file())
            self.assertGreater(model.mean[31], .02)
            self.assertGreater(np.sqrt(model.var[31]), .01)
            torch.manual_seed(0)
            initial = RecurrentStackActor()
            self.assertTrue(any(not torch.equal(p, q) for p, q in
                                zip(model.network.parameters(), initial.parameters())))


if __name__ == '__main__':
    unittest.main()
