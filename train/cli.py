"""Shared command-line controls for reproducible RL experiments."""
import argparse


def configure_training_cli(exp_params, default_run_name, argv=None):
    """Apply CLI overrides and return the output run name.

    Defaults preserve the repository configuration. Explicit --seeds must be
    unique; when --runs is omitted, its length determines the run count.
    """
    parser = argparse.ArgumentParser(
        description="Train an RL battery-dispatch agent with reproducible runs."
    )
    parser.add_argument('--runs', type=int, default=None,
                        help='number of independent training runs')
    parser.add_argument('--episodes', type=int, default=None,
                        help='complete passes through the training CSV per run')
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument('--seeds', type=int, nargs='+', default=None,
                            help='explicit seed for each run, e.g. --seeds 11 22 33')
    seed_group.add_argument('--base-seed', type=int, default=None,
                            help='first seed; subsequent runs use consecutive integers')
    parser.add_argument('--run-name', default=default_run_name,
                        help='unique output folder name for this experiment batch')
    args = parser.parse_args(argv)

    if args.runs is not None and args.runs < 1:
        parser.error('--runs must be at least 1')
    if args.episodes is not None and args.episodes < 1:
        parser.error('--episodes must be at least 1')
    if not args.run_name.strip() or args.run_name in {'.', '..'} or '/' in args.run_name or '\\' in args.run_name:
        parser.error('--run-name must be a non-empty folder name without path separators')

    if args.episodes is not None:
        exp_params['n_episodes'] = args.episodes

    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            parser.error('--seeds must contain distinct integers')
        if args.runs is None:
            exp_params['n_runs'] = len(args.seeds)
        elif args.runs != len(args.seeds):
            parser.error('when using --seeds, --runs must equal the number of supplied seeds')
        exp_params['n_runs'] = len(args.seeds)
        exp_params['seeds'] = list(args.seeds)
        exp_params['seed'] = int(args.seeds[0])
    else:
        if args.runs is not None:
            exp_params['n_runs'] = args.runs
        if args.base_seed is not None:
            exp_params['seed'] = args.base_seed
        exp_params.pop('seeds', None)

    if exp_params['n_runs'] < 1:
        parser.error('configured run count must be at least 1')
    return args.run_name



def configure_xrl_cli(argv=None):
    """Parse command-line options for post-training XRL evaluation.

    This parser is deliberately separate from configure_training_cli so
    existing training entry points and their arguments remain unchanged.
    """
    parser = argparse.ArgumentParser(
        description="Run post-training XRL analyses on saved battery-RL agents."
    )
    parser.add_argument("--algorithm", choices=("dqn", "ppo", "sac", "all"),
                        default="all")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of complete evaluation episodes to record.")
    parser.add_argument("--runs", type=int, nargs="*",
                        help="Run indices to evaluate; default is all discovered runs.")
    parser.add_argument("--dqn-config", default=None,
                        help="Importable module containing the DQN experiment configuration.")
    parser.add_argument("--ppo-config", default=None,
                        help="Importable module containing the PPO experiment configuration.")
    parser.add_argument("--sac-config", default=None,
                        help="Importable module containing the SAC experiment configuration.")
    parser.add_argument("--output-dir", default="analysis/explainability/results")
    parser.add_argument("--max-q1-rows", type=int, default=512)
    parser.add_argument("--q1-seed", type=int, default=17)
    parser.add_argument("--forecast-start-offset", type=int, choices=(0, 1),
                        default=None,
                        help="Required to enable Q3; set only after verifying TFT h00 alignment.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction,
                        default=True)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.max_q1_rows < 1:
        parser.error("--max-q1-rows must be at least 1")
    return args
