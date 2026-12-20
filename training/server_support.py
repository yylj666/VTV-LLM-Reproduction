"""Server-specific loading and recovery hooks for the official VTV training loop."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch


MODEL_REVISION = 'd149729398750b98c0af14eb82c78cfe92750796'
ENCODER_SHA256 = '613ba851d5767e239cca822d443974fbe2e0e9a12da17ba66168bd66d0d804ba'
RUN_STATE = {}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_split_records(records, allowed_objects, available_videos):
    for index, record in enumerate(records):
        for turn in record[1:]:
            for name in turn.get('video', []):
                path = Path(name)
                if path.name != name or name not in available_videos:
                    raise ValueError(f'Invalid video in QA {index}: {name}')
                object_name = path.stem.rsplit('_', 1)[0]
                if object_name not in allowed_objects:
                    raise ValueError(f'Cross-split object in QA {index}: {object_name}')


def training_contract(config):
    keys = ('stage', 'model_revision', 'seed', 'llm_gradient_accumulation_steps',
            'max_train_steps', 'llm_lr', 'projection_lr', 'optimizer', 'r',
            'lora_alpha', 'lora_dropout', 'target_modules', 'modules_to_save')
    contract = {key: config.get(key) for key in keys}
    contract['data_hashes'] = [file_hash(path) for path in config['train_files']]
    return contract


def validate_bundle(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'bundle.json').read_text(encoding='utf-8'))
    required = {'project.pt', 'output_token_rows.pt', 'training_state.pt'}
    required.add('input_embedding.pt' if manifest['stage'] == 'stage2' else 'adapter/adapter_config.json')
    if not required.issubset(manifest['files']):
        raise ValueError('Incomplete training bundle')
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != expected:
            raise ValueError(f'Bundle checksum failure: {name}')
    return manifest


def load_language_weights(llm, root, config):
    from peft import PeftModel

    root = Path(root)
    manifest = validate_bundle(root)
    if manifest['stage'] == 'stage3':
        llm = PeftModel.from_pretrained(llm, root / 'adapter', is_trainable=config.get('train', True))
    else:
        weight = torch.load(root / 'input_embedding.pt', map_location='cpu', weights_only=True)['weight']
        with torch.no_grad():
            llm.get_input_embeddings().weight.copy_(weight)
    rows = torch.load(root / 'output_token_rows.pt', map_location='cpu', weights_only=True)
    with torch.no_grad():
        llm.get_output_embeddings().weight[rows['start']:].copy_(rows['weight'])
    return llm


def load_weight_bundle(model, root, config):
    validate_bundle(root)
    model.llm = load_language_weights(model.llm, root, config)
    model.project.load_state_dict(torch.load(Path(root) / 'project.pt', map_location='cpu', weights_only=True), strict=True)
    return model


def save_training_bundle(root, model, tokenizer, optimizers, scheduler, progress, config):
    root = Path(root)
    temporary = root.with_name(root.name + '.saving')
    temporary.mkdir(parents=True, exist_ok=False)
    tokenizer.save_pretrained(temporary / 'tokenizer')
    torch.save({key: value.detach().cpu() for key, value in model.project.state_dict().items()}, temporary / 'project.pt')
    if config['stage'] == 'stage3':
        model.llm.save_pretrained(temporary / 'adapter', safe_serialization=True, save_embedding_layers=False)
    else:
        torch.save({'weight': model.llm.get_input_embeddings().weight.detach().cpu()}, temporary / 'input_embedding.pt')
    start = config['video_token_start']
    torch.save(dict(start=start, weight=model.llm.get_output_embeddings().weight[start:].detach().cpu()),
               temporary / 'output_token_rows.pt')
    numpy_state = np.random.get_state()
    state = dict(
        optimizers=[optimizer.state_dict() for optimizer in optimizers],
        scheduler=scheduler.state_dict() if scheduler else None,
        progress=progress, contract=training_contract(config),
        python_rng=random.getstate(),
        numpy_rng=(numpy_state[0], torch.from_numpy(numpy_state[1].astype('int64')), *numpy_state[2:]),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    torch.save(state, temporary / 'training_state.pt')
    manifest = dict(
        format_version=1, stage=config['stage'], model_revision=config.get('model_revision'),
        config=config, progress=progress,
        files={path.relative_to(temporary).as_posix(): file_hash(path)
               for path in sorted(temporary.rglob('*')) if path.is_file()},
    )
    write_json(temporary / 'bundle.json', manifest)
    temporary.rename(root)
    return root


def verify_optimizer_value(actual, expected, name):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or expected.shape != actual.shape or expected.dtype != actual.dtype or not torch.equal(expected.cpu(), actual.detach().cpu()):
            raise ValueError(f'Optimizer tensor restoration changed: {name}')
    elif isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f'Optimizer mapping restoration changed: {name}')
        for key, value in expected.items():
            verify_optimizer_value(actual[key], value, f'{name}/{key}')
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise ValueError(f'Optimizer sequence restoration changed: {name}')
        for index, value in enumerate(expected):
            verify_optimizer_value(actual[index], value, f'{name}/{index}')
    elif actual != expected:
        raise ValueError(f'Optimizer scalar restoration changed: {name}')


def restore_training_bundle(root, model, optimizers, scheduler, config):
    validate_bundle(root)
    state = torch.load(Path(root) / 'training_state.pt', map_location='cpu', weights_only=True)
    if state['contract'] != training_contract(config):
        raise ValueError('Resume training contract changed')
    if len(state['optimizers']) != len(optimizers):
        raise ValueError('Resume optimizer count changed')
    for optimizer, saved in zip(optimizers, state['optimizers']):
        optimizer.load_state_dict(saved)
        restored = optimizer.state_dict()
        for parameter_id, values in saved['state'].items():
            for name, expected in values.items():
                actual = restored['state'][parameter_id][name]
                verify_optimizer_value(actual, expected, f'{parameter_id}/{name}')
    if scheduler:
        scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['python_rng'])
    numpy_state = state['numpy_rng']
    np.random.set_state((numpy_state[0], numpy_state[1].numpy().astype('uint32'), *numpy_state[2:]))
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    print(json.dumps(dict(optimizer_state_verified=True)), flush=True)
    return state['progress']


def load_llm_and_tokenizer(config, new_tokens):
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base = Path(config['base_model_path'])
    reference = json.loads((base / 'download_reference.json').read_text(encoding='utf-8'))
    if reference['revision'] != MODEL_REVISION or not reference.get('all_files_verified'):
        raise ValueError('Base model requires complete pinned hash verification')
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side='left')
    original_length = len(tokenizer)
    tokenizer.add_tokens([token for token in new_tokens if token not in tokenizer.get_vocab()])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16,
        device_map={'': 'cuda:0'}, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    if llm.config.tie_word_embeddings:
        raise ValueError('Expected untied Qwen2.5-7B input and output weights')
    llm.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    with torch.no_grad():
        mean = llm.get_input_embeddings().weight[:original_length].mean(dim=0, dtype=torch.float32)
        llm.get_input_embeddings().weight[original_length:].copy_(mean)
    config['video_token_start'] = original_length
    llm = prepare_model_for_kbit_training(
        llm, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    llm.config.use_cache = False
    restore = config.get('resume_bundle') or config.get('initial_bundle')
    if restore:
        manifest = validate_bundle(restore)
        if manifest['model_revision'] != MODEL_REVISION:
            raise ValueError('Checkpoint base model revision changed')
        saved_tokenizer = AutoTokenizer.from_pretrained(Path(restore) / 'tokenizer', local_files_only=True)
        if saved_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError('Checkpoint tokenizer differs from the deterministic video vocabulary')
        llm = load_language_weights(llm, restore, config)
        config['projection_path'] = str(Path(restore) / 'project.pt')
    if llm.config.tie_word_embeddings or llm.get_input_embeddings().weight.data_ptr() == llm.get_output_embeddings().weight.data_ptr():
        raise ValueError('7B input/output weight independence changed during loading')
    return llm, tokenizer, str(base), None


def configure_lora(llm, config):
    from peft import LoraConfig, PeftModel, get_peft_model

    if isinstance(llm, PeftModel):
        return llm
    return get_peft_model(llm, LoraConfig(
        r=config['r'], lora_alpha=config['lora_alpha'], lora_dropout=config['lora_dropout'],
        target_modules=config['target_modules'], modules_to_save=config['modules_to_save'],
        bias='none', task_type='CAUSAL_LM',
    ))


def load_encoder(model, config):
    checkpoint = Path(config['encoder_path'])
    if file_hash(checkpoint) != ENCODER_SHA256:
        raise ValueError('Encoder hash differs from the author checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for container in ('model', 'module', 'state_dict'):
        if container in state:
            state = state[container]
            break
    normalized = {key.removeprefix('module.').removeprefix('model.'): value for key, value in state.items()}
    model.encoder.model.load_state_dict(normalized, strict=True)
    model.encoder.requires_grad_(False).eval()
    print(json.dumps(dict(encoder_loaded=True, sha256=ENCODER_SHA256)), flush=True)


def make_optimizer(parameters, learning_rate):
    import bitsandbytes as bnb
    return bnb.optim.AdamW8bit(parameters, lr=learning_rate, weight_decay=0.01)


def bind_training(model, tokenizer, config, exp_name, optimizer_llm, optimizer_project, scheduler):
    optimizers = [optimizer for optimizer in (optimizer_llm, optimizer_project) if optimizer is not None]
    progress = dict(microsteps=0, optimizer_updates=0, losses=[], elapsed_seconds=0.0)
    if config.get('resume_bundle'):
        progress = restore_training_bundle(config['resume_bundle'], model, optimizers, scheduler, config)
        probe_file = Path(config['resume_bundle']) / 'recovery_probe.json'
        if probe_file.exists():
            expected = json.loads(probe_file.read_text(encoding='utf-8'))
            actual = recovery_probe(model, tokenizer, config)
            if abs(actual['loss'] - expected['loss']) > 0.001:
                raise ValueError('Restored fixed-sample loss changed')
            if not torch.allclose(torch.tensor(actual['logits']), torch.tensor(expected['logits']), atol=0.001, rtol=0.001):
                raise ValueError('Restored fixed-sample logits changed')
            print(json.dumps(dict(recovery_probe_verified=True, loss=actual['loss'])), flush=True)
    run = Path(config['exps_path']) / exp_name
    config['run_directory'] = str(run)
    RUN_STATE.clear()
    RUN_STATE.update(model=model, tokenizer=tokenizer, config=config, run=run,
                     optimizers=optimizers, scheduler=scheduler, progress=progress,
                     started=time.monotonic(), prior_elapsed=progress['elapsed_seconds'], micro_losses=[])
    model.encoder.eval()
    write_json(run / 'trainable_parameters.json', {
        'trainable_parameters': sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        'tensors': {name: dict(shape=list(parameter.shape), dtype=str(parameter.dtype))
                    for name, parameter in model.named_parameters() if parameter.requires_grad},
    })
    print(json.dumps(dict(stage=config['stage'], resume_microsteps=progress['microsteps'],
                          trainable=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))), flush=True)
    return progress['microsteps']


def check_loss(loss):
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    RUN_STATE['micro_losses'].append(float(loss.detach()))


def check_gradients(model):
    norms = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise ValueError(f'Trainable parameter has no gradient: {name}')
            norm = parameter.grad.detach().norm()
            if not torch.isfinite(norm):
                raise ValueError(f'Nonfinite gradient: {name}')
            norms.append(float(norm))
        elif parameter.grad is not None:
            raise ValueError(f'Frozen parameter received a gradient: {name}')
    if not any(norm > 0 for norm in norms):
        raise ValueError('All trainable gradients are zero')


def record_update(microsteps):
    state = RUN_STATE
    progress = state['progress']
    progress['microsteps'] = microsteps
    progress['optimizer_updates'] += 1
    loss = sum(state['micro_losses']) / len(state['micro_losses'])
    state['micro_losses'].clear()
    progress['losses'].append(loss)
    progress['elapsed_seconds'] = state['prior_elapsed'] + time.monotonic() - state['started']
    row = dict(stage=state['config']['stage'], microsteps=microsteps,
               optimizer_updates=progress['optimizer_updates'], loss=loss,
               elapsed_seconds=round(progress['elapsed_seconds'], 3),
               peak_allocated_GiB=round(torch.cuda.max_memory_allocated()/1024**3, 3),
               peak_reserved_GiB=round(torch.cuda.max_memory_reserved()/1024**3, 3))
    with (state['run'] / 'training.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    stop = state['config'].get('stop_after_updates')
    if progress['elapsed_seconds'] >= state['config'].get('max_wall_seconds', 57600):
        maybe_save_checkpoint(state['model'], state['tokenizer'], state['config'], state['run'].name)
        raise TimeoutError('Stage wall-time limit reached at an optimizer boundary')
    return bool(stop and progress['optimizer_updates'] >= stop)


def maybe_save_checkpoint(model, tokenizer, config, exp_name, suffix=None):
    state = RUN_STATE
    name = 'final' if suffix is None else f"checkpoint-{state['progress']['optimizer_updates']:06d}"
    root = state['run'] / name
    save_training_bundle(root, model, tokenizer, state['optimizers'], state['scheduler'],
                         state['progress'], config)
    if config.get('verify_probe'):
        probe = recovery_probe(model, tokenizer, config)
        write_json(root / 'recovery_probe.json', probe)
        manifest = json.loads((root / 'bundle.json').read_text(encoding='utf-8'))
        manifest['files']['recovery_probe.json'] = file_hash(root / 'recovery_probe.json')
        write_json(root / 'bundle.json', manifest)
    print(json.dumps(dict(checkpoint=str(root))), flush=True)
    write_json(config['result_file'], dict(stage=config['stage'], final_bundle=str(root), progress=state['progress']))
    folders = sorted(state['run'].glob('checkpoint-*'))
    keep = config.get('keep_checkpoints', 1)
    for folder in folders[:-keep]:
        resolved = folder.resolve()
        if folder.is_symlink() or not resolved.is_relative_to(state['run'].resolve()):
            raise ValueError('Invalid checkpoint retention path')
        shutil.rmtree(resolved)


def recovery_probe(model, tokenizer, config):
    from transformers import VideoMAEImageProcessor
    from utils.dataset import TactileLLMDataset

    processor = VideoMAEImageProcessor.from_pretrained(config['videomae_model_name'], local_files_only=True)
    dataset = TactileLLMDataset(processor, config['train_files'], 'train', tokenizer)
    question, answer, pixels, _, _, _, indices = dataset[0]
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        output, _ = model(question=question, answer_tokens=answer.unsqueeze(0),
                          tactile_pixel_values=pixels.unsqueeze(0), all_indices=indices.unsqueeze(0))
        result = dict(loss=float(output.loss), logits=output.logits[0, -1, :32].float().cpu().tolist())
    model.train(was_training)
    model.encoder.eval()
    return result


def evaluate(model, tokenizer, config, loader, split_name, output_name, exp_name):
    model.eval()
    rows = []
    limit = config.get('eval_limit')
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if limit and index >= limit:
                break
            question, answer_tokens, pixels, paths, question_type, question_step, indices = batch
            control = config.get('visual_control')
            if control == 'blank_video':
                pixels = torch.zeros_like(pixels)
            elif control == 'wrong_video':
                original = Path(paths[0][0]).stem.rsplit('_', 1)[0]
                alternate = next(candidate for candidate, record in enumerate(loader.dataset.samples)
                                 if Path(record[1]['video'][0]).stem.rsplit('_', 1)[0] != original)
                wrong = loader.dataset[alternate]
                pixels = wrong[2].unsqueeze(0)
            embeddings, mask = model.build_generation_inputs(question, pixels, indices)
            task = question_type[0]
            budget = 120 if task.endswith('tactile_feature_assessment') else 220
            output = model.llm.generate(inputs_embeds=embeddings, attention_mask=mask,
                                        do_sample=False, max_new_tokens=budget, use_cache=True,
                                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            ids = output[0].tolist()
            row = dict(index=index, question_type=task,
                       question=''.join(chunk[0] if isinstance(chunk, (list, tuple)) else chunk for chunk in question),
                       videos=[path[0] if isinstance(path, (list, tuple)) else path for path in paths],
                       reference=tokenizer.decode(answer_tokens[0], skip_special_tokens=True),
                       generation=tokenizer.decode(ids, skip_special_tokens=True), token_ids=ids,
                       ended_with_eos=bool(ids and ids[-1] == tokenizer.eos_token_id),
                       length_limit_reached=len(ids) >= budget)
            rows.append(row)
            if (index + 1) % 10 == 0:
                print(json.dumps(dict(evaluated=index + 1, split=split_name)), flush=True)
    root = Path(config['exps_path']) / exp_name
    write_json(root / output_name, rows)
    write_json(config['result_file'], dict(predictions=str(root / output_name), count=len(rows),
                                         bundle=config.get('resume_bundle') or config.get('initial_bundle')))
    print(json.dumps(dict(evaluation_complete=str(root / output_name), count=len(rows))), flush=True)
