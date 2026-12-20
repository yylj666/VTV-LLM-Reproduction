"""Evaluate the checkpoint selected using validation attributes on the held-out test."""

import copy
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import yaml
import torch

from server_support import recovery_probe, write_json
from summarize_predictions import summarize_file


ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / 'results/selected-evaluation-state.json'
STATE = dict(status='waiting', completed={})


def execute(name, config):
    config['result_file'] = str(ROOT / 'results' / f'{name}.json')
    path = ROOT / 'configs' / f'{name}.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    STATE.update(status='running', phase=name)
    write_json(STATUS, STATE)
    with (ROOT / 'logs' / f'{name}.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', str(ROOT / 'training/train_llm.py'),
                        '--config', str(path), '--exp_id', name],
                       cwd=ROOT / 'training', stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=7200)
    result = json.loads(Path(config['result_file']).read_text())
    summary, _ = summarize_file(result['predictions'])
    STATE['completed'][name] = dict(result=result, summary=summary)
    write_json(STATUS, STATE)
    print(json.dumps(dict(completed=name)), flush=True)
    return summary


def run():
    while True:
        pipeline = json.loads((ROOT / 'results/pipeline.json').read_text())
        if pipeline['status'] == 'complete':
            break
        if pipeline['status'] == 'failed':
            raise RuntimeError('Main pipeline failed before selected-model evaluation')
        time.sleep(20)
    from infer_server import load_model
    stage3_bundle = Path(json.loads((ROOT / 'results/stage3-full.json').read_text())['final_bundle'])
    stage3_config = json.loads((stage3_bundle / 'bundle.json').read_text())['config']
    model, tokenizer, processor = load_model(stage3_bundle, ROOT)
    actual = recovery_probe(model, tokenizer, stage3_config)
    expected = json.loads((stage3_bundle / 'recovery_probe.json').read_text())
    maximum_difference = max(abs(first-second) for first,second in zip(actual['logits'], expected['logits']))
    if abs(actual['loss']-expected['loss']) > 0.001 or maximum_difference > 0.001:
        raise ValueError('Stage3 inference loading differs from its saved recovery probe')
    write_json(ROOT / 'results/stage3-inference-recovery.json', dict(
        inference_probe_verified=True, loss=actual['loss'], maximum_logit_difference=maximum_difference))
    del model, tokenizer, processor
    gc.collect()
    torch.cuda.empty_cache()
    source = yaml.safe_load((ROOT / 'configs/stage2-full.yaml').read_text())
    selected = json.loads((ROOT / 'results/model-selection.json').read_text())
    # Stage 3 was already evaluated. Always fill in the Stage 2 comparison,
    # even when a fresh run selects Stage 3 on validation.
    stage2_bundle = json.loads((ROOT / 'results/stage2-full.json').read_text())['final_bundle']
    config = copy.deepcopy(source)
    config.update(train=False, val=False, test=True, initial_bundle=stage2_bundle,
                  resume_bundle=None, verify_probe=False)
    test = execute('stage2-test', config)
    if test['count'] != 500:
        raise ValueError('Selected-model test is incomplete')
    for control in ('blank_video', 'wrong_video', 'demo'):
        current = copy.deepcopy(config)
        dataset = 'demo_three.json' if control == 'demo' else 'val_tfa.json'
        current.update(test=False, val=True,
                       val_files=[str(ROOT / 'prepared_data' / dataset)],
                       visual_control=None if control == 'demo' else control)
        summary = execute(f'stage2-{control}', current)
        if summary['count'] != (3 if control == 'demo' else 50):
            raise ValueError(f'Selected-model {control} evaluation is incomplete')
    STATE.update(status='complete', phase='complete', selected_bundle=selected['bundle'])
    write_json(STATUS, STATE)
    write_json(ROOT / 'results/selected-model-metrics.json', dict(
        selection=selected,
        stage2_validation=json.loads((ROOT / 'results/stage2-validation-metrics.json').read_text()),
        evaluations={name:value['summary'] for name,value in STATE['completed'].items()}))


if __name__ == '__main__':
    try:
        write_json(STATUS, STATE)
        run()
    except BaseException as error:
        STATE.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        write_json(STATUS, STATE)
        raise
