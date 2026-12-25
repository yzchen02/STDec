#!/usr/bin/env python3
"""Unified STDec evaluation entry point. --dry-run never loads a model."""
import argparse, getpass, json, os, pathlib, shlex, subprocess, sys, tempfile, warnings
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models'))
from stdec_paths import LLADA_MODEL_PATH, DREAM_MODEL_PATH, LAVIDA_MODEL_PATH, VISION_ENCODER_PATH, DATA_CACHE_ROOT
from stdec_metrics import read_new_score, read_score, report_run, score_files, summarize_run
TEXT_TASKS = ['gpqa', 'gsm8k', 'humaneval', 'math', 'mbpp']
TASKS = {
    'llada': TEXT_TASKS,
    'dream': TEXT_TASKS,
    'lavida': ['mathvista_testmini_format', 'mathvision_testmini', 'mathverse_testmini_vision_dominant'],
}
LAVIDA_JUDGE_TASKS = {'mathvista_testmini_format', 'mathverse_testmini_vision_dominant'}
CHECKPOINTS = {
    'llada': [LLADA_MODEL_PATH],
    'dream': [DREAM_MODEL_PATH],
    'lavida': [LAVIDA_MODEL_PATH, VISION_ENCODER_PATH],
}


def checkpoint_problem(directory):
    path = pathlib.Path(directory)
    if not (path / 'config.json').is_file():
        return f'Missing {path / "config.json"}'
    for index_name, weight_name in (
        ('model.safetensors.index.json', 'model.safetensors'),
        ('pytorch_model.bin.index.json', 'pytorch_model.bin'),
    ):
        index = path / index_name
        if (path / weight_name).is_file():
            return None
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text())['weight_map'].values())
            except (ValueError, KeyError, TypeError, AttributeError):
                return f'Invalid weight index {index}'
            if not shards:
                return f'Empty weight index {index}'
            missing = sorted(shard for shard in shards if not (path / shard).is_file())
            return f'Missing weight shards in {path}: {", ".join(missing)}' if missing else None
    return f'Missing weights in {path}'


def judge_api_settings(*, prompt):
    settings = {name: os.environ.get(name, '').strip()
                for name in ('OPENAI_API_URL', 'OPENAI_API_KEY')}
    if prompt and sys.stdin.isatty():
        if not settings['OPENAI_API_URL']:
            settings['OPENAI_API_URL'] = input('LaViDa Chat Completions URL > ').strip()
        if settings['OPENAI_API_URL'] and not settings['OPENAI_API_KEY']:
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                settings['OPENAI_API_KEY'] = getpass.getpass('LaViDa API key (hidden) > ').strip()
    return settings


p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
p.add_argument('--model', choices=[*TASKS, 'all'], required=True)
p.add_argument('--task', nargs='+', default=['all'], metavar='TASK',
               help='One or more tasks in run order, or all (default).')
p.add_argument('--method', choices=['baseline', 'stdec', 'compare'], default='stdec',
               help='Run baseline, STDec (default), or baseline followed by STDec.')
p.add_argument('--skip-lavida', action='store_true', help='Omit LaViDa from the evaluation.')
p.add_argument('--tokens', type=int)
p.add_argument('--steps', type=int)
p.add_argument('--block-size', type=int)
p.add_argument('--generation-options', type=json.loads, default={})
p.add_argument('--check-only', action='store_true', help=argparse.SUPPRESS)
p.add_argument('--python', default=sys.executable)
p.add_argument('--max-num-workers', type=int, default=1)
p.add_argument('--num-gpus', type=int, default=int(os.environ.get('NUM_GPUS', '1')))
p.add_argument('--dry-run', action='store_true')
a, extra = p.parse_known_args()
if a.max_num_workers < 1 or a.num_gpus < 1:
    p.error('Worker/GPU counts must be positive.')
if a.model == 'all' and a.task != ['all']:
    p.error('Use --task all when selecting all models.')

if a.skip_lavida and a.model == 'lavida':
    p.error('--skip-lavida cannot be used with --model lavida.')

budget = (a.tokens, a.steps, a.block_size)
if any(value is not None for value in budget):
    if a.model == 'all' or any(value is None or value < 1 for value in budget):
        p.error('Select one model and supply positive --tokens, --steps and --block-size together.')
    tokens, steps, block = budget
    if tokens % block or steps % (tokens // block):
        p.error('Tokens must be divisible by block size and steps by the number of blocks.')
else:
    budget = None
if not isinstance(a.generation_options, dict):
    p.error('--generation-options must be a JSON object.')

selected_models = list(TASKS) if a.model == 'all' else [a.model]
if a.skip_lavida:
    selected_models = [model for model in selected_models if model != 'lavida']
selected_tasks = {}
for model in selected_models:
    tasks = TASKS[model]
    if a.task == ['all']:
        selected_tasks[model] = tasks
    else:
        invalid_tasks = [task for task in a.task if task not in tasks]
        if invalid_tasks:
            p.error(f'Unsupported tasks for {model}: {", ".join(invalid_tasks)}. '
                    f'Use one or more of {", ".join(tasks)}, or all by itself.')
        selected_tasks[model] = a.task

judge_settings = {}
needs_judge = LAVIDA_JUDGE_TASKS.intersection(selected_tasks.get('lavida', ()))
if (a.method == 'compare' or a.model == 'all' or budget or a.check_only or needs_judge) and not a.dry_run:
    problems = []
    for model in selected_models:
        for directory in CHECKPOINTS[model]:
            problem = checkpoint_problem(directory)
            if problem:
                problems.append(problem)
    if needs_judge and not a.check_only:
        try:
            judge_settings = judge_api_settings(prompt=not problems)
        except (EOFError, KeyboardInterrupt):
            p.error('LaViDa judge setup cancelled.')
        except getpass.GetPassWarning:
            p.error('Cannot hide API key input in this terminal. Set OPENAI_API_KEY in the environment.')
        problems.extend(f'Set {name} for LaViDa judging' for name, value in judge_settings.items() if not value)
    if problems:
        p.error('\n  '.join(['Evaluation prerequisites are missing.', *problems]))

if a.check_only:
    raise SystemExit(0)

methods = ('baseline', 'stdec') if a.method == 'compare' else (a.method,)
plan = [(method, model, task) for method in methods for model in selected_models
        for task in selected_tasks[model]]
for method, model, task in plan:
    env = os.environ.copy()
    env.update(LLADA_MODEL_PATH=LLADA_MODEL_PATH, DREAM_MODEL_PATH=DREAM_MODEL_PATH,
               LAVIDA_MODEL_PATH=LAVIDA_MODEL_PATH, LLADA_VISION_ENCODER=VISION_ENCODER_PATH,
               COMPASS_DATA_CACHE=DATA_CACHE_ROOT, STDEC_EVAL_METHOD=method)
    output_root = ROOT / 'outputs'
    if a.method != 'stdec' or budget:
        output_root = output_root / 'comparison' / method
    out = output_root / model / task
    options = a.generation_options.copy()
    if model == 'lavida':
        env.update(judge_settings)
        cwd = ROOT
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'models'),str(ROOT/'evaluation/lmms_eval'),env.get('PYTHONPATH','')])
        tokens, steps, block = budget or (512, 512, 512)
        token_budget = tokens
        batch_size = options.pop('batch_size', 1)
        vision_kwargs = {
            'prefix_lm': False, 'schedule': 'shift', 'schedule__shift': 0.33,
            'sigma': 1.0, 'kernel_size': 5, 'low_conf_threshold': 0.3,
            'high_conf_threshold': 0.9, 'relax_factor': 0.85,
            **options,
            'max_new_tokens': tokens, 'steps': steps, 'block_length': block,
            'step_per_block': steps // (tokens // block), 'use_stdec': method == 'stdec',
        }
        generation_kwargs = ','.join(f'{key}={value}' for key, value in vision_kwargs.items())
        cmd = [a.python,'-m','accelerate.commands.launch','--num_processes',str(a.num_gpus),
               '-m','lmms_eval','--model','llava_llada',
               '--model_args',f'pretrained={LAVIDA_MODEL_PATH},conv_template=llada,model_name=llava_llada,output_path={out}',
               '--tasks',task,'--batch_size',str(batch_size),'--gen_kwargs',
               generation_kwargs,
               '--output_path',str(out)] + extra
    else:
        cwd = ROOT/'evaluation/opencompass'
        env['PYTHONPATH'] = os.pathsep.join([str(cwd),str(ROOT/'models'),env.get('PYTHONPATH','')])
        cfg = ROOT/'configs'/model/(task+'.py')
        if not cfg.is_file(): p.error(f'Missing config: {cfg}')
        if budget:
            options.update(zip(('gen_length', 'gen_steps', 'gen_blocksize'), budget))
        token_budget = options.get('gen_length')
        if options:
            env['STDEC_GENERATION_OPTIONS'] = json.dumps(options)
        cmd = [a.python,'run.py',str(cfg),'-w',str(out),'--max-num-workers',str(a.max_num_workers)] + extra
    if (a.method != 'stdec' or budget) and not a.dry_run:
        print(f'[{method}] {model}/{task}', flush=True)
    print('cwd:',cwd,flush=True)
    display = cmd
    if model != 'lavida' and options:
        display = ['env', f'STDEC_EVAL_METHOD={method}',
                   f'STDEC_GENERATION_OPTIONS={env["STDEC_GENERATION_OPTIONS"]}', *cmd]
    print(shlex.join(display), flush=True)
    if not a.dry_run:
        missing = [path for path in CHECKPOINTS[model] if not (pathlib.Path(path)/'config.json').is_file()]
        if missing: p.error('Missing checkpoint: '+', '.join(missing)+f'. Run: python scripts/download_models.py --model {model}')
        previous = score_files(out, model, task) if model != 'lavida' else {}
        with tempfile.TemporaryDirectory(prefix='stdec-metrics-') as metrics_dir:
            env.update(STDEC_METRICS_DIR=metrics_dir, STDEC_REPORT_ONLY='1')
            result = subprocess.run(cmd, cwd=cwd, env=env)
            totals = summarize_run(metrics_dir) if result.returncode == 0 else None
            score = None
            if result.returncode == 0:
                if model == 'lavida':
                    score = read_score(pathlib.Path(metrics_dir) / 'score.json', model, task)
                else:
                    score = read_new_score(out, model, task, previous)
            resolved_budget = pathlib.Path(metrics_dir) / 'token-budget.txt'
            if resolved_budget.is_file():
                token_budget = int(resolved_budget.read_text())
        model_name = pathlib.Path(CHECKPOINTS[model][0]).name
        report_run(out, model=model_name, method=method, task=task,
                   token_budget=token_budget, totals=totals, score=score)
        if result.returncode:
            raise SystemExit(result.returncode)
