"""Run the validated 7B stages and evaluation through the upstream entry point."""

import copy
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import yaml

from server_support import validate_bundle, write_json


ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / 'results/pipeline.json'
START = time.monotonic()
STATE = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='running', completed=[])


def execute(name, config):
    if time.monotonic() - START > 40 * 3600:
        raise TimeoutError('Pipeline reached its 40-hour budget')
    result_file = ROOT / 'results' / f'{name}.json'
    previous = next((entry['result'] for entry in STATE['completed'] if entry['name'] == name), None)
    if previous is None and result_file.exists():
        previous = json.loads(result_file.read_text(encoding='utf-8'))
    if previous:
        if config.get('train'):
            bundle = Path(previous.get('final_bundle', ''))
            target = min(config['max_train_steps'],
                         (config.get('stop_after_updates') or 10**9) * config['llm_gradient_accumulation_steps'])
            complete = bundle.name == 'final' and previous.get('progress', {}).get('microsteps', 0) >= target
            if complete:
                validate_bundle(bundle)
        else:
            predictions = Path(previous.get('predictions', ''))
            complete = predictions.is_file() and len(json.loads(predictions.read_text())) == previous.get('count')
        if complete:
            if not any(entry['name'] == name for entry in STATE['completed']):
                STATE['completed'].append(dict(name=name, result=previous))
            print(json.dumps(dict(reused_completed=name)), flush=True)
            return previous
    if config.get('train'):
        candidates = []
        for run in (ROOT / 'outputs').glob(f'*_{name}'):
            for bundle in list(run.glob('checkpoint-*')) + [run / 'final']:
                if (bundle / 'bundle.json').is_file() and not bundle.is_symlink():
                    manifest = json.loads((bundle / 'bundle.json').read_text())
                    candidates.append((manifest['progress']['microsteps'], bundle))
        for _, bundle in sorted(candidates, key=lambda item: item[0], reverse=True):
            try:
                manifest = validate_bundle(bundle)
            except (ValueError, OSError):
                continue
            config['resume_bundle'] = str(bundle)
            prior_elapsed = manifest['progress']['elapsed_seconds']
            if prior_elapsed >= config.get('max_wall_seconds', 57600):
                config['max_wall_seconds'] = prior_elapsed + max(60, 40 * 3600 - (time.monotonic() - START))
            print(json.dumps(dict(resuming=name, bundle=str(bundle))), flush=True)
            break
    config['result_file'] = str(result_file)
    config_file = ROOT / 'configs' / f'{name}.yaml'
    config_file.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    STATE.update(phase=name, elapsed_seconds=round(time.monotonic() - START, 2))
    write_json(STATUS, STATE)
    print(json.dumps(dict(starting=name)), flush=True)
    with (ROOT / 'logs' / f'{name}.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'training/train_llm.py'),
                        '--config', str(config_file), '--exp_id', name],
                       cwd=ROOT / 'training', stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=max(60, 40 * 3600 - (time.monotonic() - START)))
    result = json.loads(result_file.read_text(encoding='utf-8'))
    STATE['completed'].append(dict(name=name, result=result))
    write_json(STATUS, STATE)
    print(json.dumps(dict(completed=name)), flush=True)
    return result


def evaluate_config(template, bundle):
    config = copy.deepcopy(template)
    config.update(train=False, val=True, test=False, initial_bundle=bundle, resume_bundle=None,
                  verify_probe=False, stop_after_updates=None)
    return config


def run():
    for folder in ('logs', 'results', 'configs', 'outputs'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    if STATUS.exists():
        previous_state = json.loads(STATUS.read_text(encoding='utf-8'))
        STATE.update(previous_state)
        STATE.update(status='running', resumed_utc=datetime.now(timezone.utc).isoformat())
        STATE.pop('error', None)
        STATE.pop('traceback', None)
        previous_elapsed = max(STATE.get('elapsed_seconds', 0),
                               (datetime.now(timezone.utc) - datetime.fromisoformat(STATE['started_utc'])).total_seconds())
        global START
        START = time.monotonic() - previous_elapsed
    while not (ROOT / 'models/Qwen2.5-7B/download_reference.json').exists():
        if time.monotonic() - START > 3600:
            raise TimeoutError('Verified model download has not completed within one hour')
        STATE['phase'] = 'waiting_for_verified_model'
        write_json(STATUS, STATE)
        time.sleep(20)
    subprocess.run([sys.executable, str(ROOT / 'training/prepare_server.py')], check=True)
    stage2 = yaml.safe_load((ROOT / 'configs/stage2-full.yaml').read_text())
    stage3 = yaml.safe_load((ROOT / 'configs/stage3-full.yaml').read_text())
    smoke2 = yaml.safe_load((ROOT / 'configs/stage2-smoke.yaml').read_text())
    smoke3 = yaml.safe_load((ROOT / 'configs/stage3-smoke.yaml').read_text())

    smoke2a = execute('smoke-stage2-a', smoke2)
    smoke2.update(resume_bundle=smoke2a['final_bundle'], stop_after_updates=None)
    smoke2b = execute('smoke-stage2-b', smoke2)
    smoke3.update(initial_bundle=smoke2b['final_bundle'])
    smoke3a = execute('smoke-stage3-a', smoke3)
    smoke3.update(resume_bundle=smoke3a['final_bundle'], stop_after_updates=None)
    execute('smoke-stage3-b', smoke3)

    trained2 = execute('stage2-full', stage2)
    execute('stage2-validation', evaluate_config(stage2, trained2['final_bundle']))
    stage3['initial_bundle'] = trained2['final_bundle']
    trained3 = execute('stage3-full', stage3)
    final_eval = evaluate_config(stage3, trained3['final_bundle'])
    final_eval['test'] = True
    evaluation = execute('stage3-evaluation', final_eval)

    records = json.loads((ROOT / 'prepared_data/val.json').read_text())
    tfa = [record for record in records if record[0]['question_type'].endswith('tactile_feature_assessment')]
    write_json(ROOT / 'prepared_data/val_tfa.json', tfa)
    for control in ('blank_video', 'wrong_video'):
        controlled = evaluate_config(stage3, trained3['final_bundle'])
        controlled.update(val_files=[str(ROOT / 'prepared_data/val_tfa.json')], visual_control=control)
        execute(f'stage3-{control}', controlled)

    from utils.constants_video import RANKS
    from metrics import PHRASES
    template = next(record for record in json.loads((ROOT / 'prepared_data/stage2_train.json').read_text())
                    if record[0]['question_type'].endswith('tactile_feature_assessment'))
    examples = []
    for name in ('yogamat_11.mp4', 'aluminumtube_2.mp4', 'absorbentcloth_2.mp4'):
        record = copy.deepcopy(template)
        object_name = Path(name).stem.rsplit('_', 1)[0]
        record[1]['video'] = [str(ROOT / 'videos' / name)]
        phrases = [PHRASES[property_name][RANKS[property_name][object_name]][0]
                   for property_name in ('hardness', 'protrusion', 'elasticity', 'friction')]
        record[-1]['content'] = [f'It presents a {phrases[0]} and {phrases[1]} surface with {phrases[2]} and {phrases[3]}.']
        examples.append(record)
    write_json(ROOT / 'prepared_data/demo_three.json', examples)
    demo = evaluate_config(stage3, trained3['final_bundle'])
    demo['val_files'] = [str(ROOT / 'prepared_data/demo_three.json')]
    execute('stage3-demo', demo)
    # Choose with validation labels before computing any test scores.
    from summarize_predictions import summarize_file, summarize_pipeline
    scores = {}
    for stage, run_name in [('stage2', 'stage2-validation'), ('stage3', 'stage3-evaluation')]:
        info = json.loads((ROOT / 'results' / (run_name + '.json')).read_text())
        stats, _ = summarize_file(Path(info['predictions']).with_name('val_preds.json'))
        write_json(ROOT / 'results' / (stage + '-validation-metrics.json'), stats)
        scores[stage] = stats['tasks']['tactile_feature_assessment']['attribute_accuracy']
    winner = max(scores, key=scores.get)
    write_json(ROOT / 'results/model-selection.json', dict(
        stage=winner, bundle=(trained2 if winner == 'stage2' else trained3)['final_bundle'],
        criterion='Validation TFA mean attribute accuracy, ties to stage2', scores=scores))
    summary = summarize_pipeline(ROOT)
    STATE.update(status='complete', phase='complete', final_bundle=trained3['final_bundle'],
                 stage2_bundle=trained2['final_bundle'], evaluation=evaluation,
                 metric_summary=summary,
                 elapsed_seconds=round(time.monotonic() - START, 2))
    write_json(STATUS, STATE)


if __name__ == '__main__':
    lock_path = ROOT / 'pipeline.lock'
    with lock_path.open('w') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except BaseException as error:
            STATE.update(status='failed', error=repr(error), traceback=traceback.format_exc(),
                         elapsed_seconds=round(time.monotonic() - START, 2))
            write_json(STATUS, STATE)
            raise
