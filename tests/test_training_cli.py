import unittest
from train.cli import configure_training_cli


class TrainingCliTests(unittest.TestCase):
    def test_defaults_are_preserved(self):
        params = {'n_runs': 5, 'n_episodes': 20, 'seed': 22}
        name = configure_training_cli(params, 'default_name', [])
        self.assertEqual(name, 'default_name')
        self.assertEqual(params['n_runs'], 5)
        self.assertEqual(params['n_episodes'], 20)
        self.assertEqual(params['seed'], 22)

    def test_explicit_seeds_infer_run_count(self):
        params = {'n_runs': 5, 'n_episodes': 20, 'seed': 22}
        configure_training_cli(params, 'default', ['--seeds', '3', '9', '17', '--episodes', '7'])
        self.assertEqual(params['n_runs'], 3)
        self.assertEqual(params['seeds'], [3, 9, 17])
        self.assertEqual(params['n_episodes'], 7)

    def test_base_seed_and_runs(self):
        params = {'n_runs': 5, 'n_episodes': 20, 'seed': 22}
        configure_training_cli(params, 'default', ['--runs', '2', '--base-seed', '100'])
        self.assertEqual(params['n_runs'], 2)
        self.assertEqual(params['seed'], 100)


if __name__ == '__main__':
    unittest.main()
