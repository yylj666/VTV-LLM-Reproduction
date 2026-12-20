"""Audit the fixed QA pools and generate absolute-path server configurations."""

from collections import Counter
import copy
import json
from pathlib import Path

from transformers import AutoTokenizer
import yaml

from server_support import MODEL_REVISION, file_hash, verify_split_records, write_json


ROOT = Path(__file__).resolve().parent.parent
TOKENS = ['<video_start>', '<video_end>', '<video>']


def sequence_length(record, tokenizer):
    chunks = []
    for turn in record[1:-1]:
        chunks += [turn['role'], ': '] + turn['content']
        chunks += [tokenizer.eos_token + '\n' if turn['role'] == 'ASSISTANT' else '\n']
    chunks += ['ASSISTANT: ']
    question = sum(16 if '<video>' in chunk else len(tokenizer.encode(chunk, add_special_tokens=False)) for chunk in chunks)
    answer = len(tokenizer.encode(''.join(record[-1]['content']) + tokenizer.eos_token, add_special_tokens=False))
    return question + answer


def main():
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Qwen2.5-7B', local_files_only=True)
    tokenizer.add_tokens(TOKENS)
    splits = json.loads((ROOT / 'data/splits.json').read_text(encoding='utf-8'))
    available = {path.name for path in (ROOT / 'videos').glob('*.mp4')}
    object_sets = {name: set(objects) for name, objects in splits['objects'].items()}
    names = list(object_sets)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if object_sets[first] & object_sets[second]:
                raise ValueError(f'Object split overlap: {first}/{second}')
    report = {}
    for filename in ('stage2_train.json', 'stage3_train.json', 'val.json', 'test.json'):
        records = json.loads((ROOT / 'data' / filename).read_text(encoding='utf-8'))
        split = 'train' if filename.startswith('stage') else filename.split('.')[0]
        verify_split_records(records, object_sets[split], available)
        lengths = [sequence_length(record, tokenizer) for record in records]
        if max(lengths) > 512:
            raise ValueError(f'{filename} has sequences longer than cutoff512: {max(lengths)}')
        report[filename] = dict(records=len(records), tasks=dict(Counter(record[0]['question_type'] for record in records)),
                                max_sequence_length=max(lengths), source_sha256=file_hash(ROOT / 'data' / filename))
        converted = copy.deepcopy(records)
        for record in converted:
            for turn in record[1:]:
                turn['video'] = [str(ROOT / 'videos' / name) for name in turn.get('video', [])]
        write_json(ROOT / 'prepared_data' / filename, converted)
        if filename.startswith('stage'):
            selected = []
            tasks = sorted({record[0]['question_type'] for record in records})
            for task in tasks:
                indices = [index for index, record in enumerate(records) if record[0]['question_type'] == task]
                indices.sort(key=lambda index: (-lengths[index], index))
                selected += indices[:80]
            write_json(ROOT / 'prepared_data' / filename.replace('_train', '_smoke'), [converted[index] for index in selected])
    write_json(ROOT / 'results/data-audit.json', report)

    with (ROOT / 'upstream/configs/train_llm_config.yaml').open(encoding='utf-8') as handle:
        template = yaml.safe_load(handle)
    for stage in ('stage2', 'stage3'):
        config = copy.deepcopy(template)
        config.update(
            stage=stage, model_revision=MODEL_REVISION,
            base_model_path=str(ROOT / 'models/Qwen2.5-7B'),
            encoder_path=str(ROOT / 'models/vbts_encoder/vbts_encoder.pt'),
            videomae_model_name=str(ROOT / 'configs/videomae'),
            data_dir=str(ROOT / 'videos'), gpu_config=None,
            exps_path=str(ROOT / 'outputs'), redirect_stdout_to_log=False,
            train=True, val=False, test=False, seed=0,
            quantized=True, optimizer='adamw8bit', use_lora=stage == 'stage3',
            lora_trained=False, projection_path=None, tokenizer_path=None, llm_path=None,
            initial_bundle=None, resume_bundle=None,
            train_files=[str(ROOT / 'prepared_data' / f'{stage}_train.json')],
            val_files=[str(ROOT / 'prepared_data/val.json')],
            test_files=[str(ROOT / 'prepared_data/test.json')],
            max_train_steps=10000, save_freq=1600,
            keep_checkpoints=1, verify_probe=True,
            max_wall_seconds=57600, result_file=str(ROOT / 'results' / f'{stage}.json'),
        )
        for mode in ('full', 'smoke'):
            current = copy.deepcopy(config)
            if mode == 'smoke':
                current.update(
                    train_files=[str(ROOT / 'prepared_data' / f'{stage}_smoke.json')],
                    max_train_steps=320, stop_after_updates=10, save_freq=None,
                    result_file=str(ROOT / 'results' / f'smoke-{stage}-a.json'),
                )
            path = ROOT / 'configs' / f'{stage}-{mode}.yaml'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(current, allow_unicode=True), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
