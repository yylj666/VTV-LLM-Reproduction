"""Run video question answering from a saved 7B VTV training bundle."""

import argparse
import json
from pathlib import Path
import re
import time

import torch
from transformers import VideoMAEImageProcessor

import server_support
from utils.dataset import get_frames_videomae
from utils.model import MultimodalLLMForCausalLM


PREAMBLE = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"


def load_model(bundle, project_root):
    manifest = server_support.validate_bundle(bundle)
    config = manifest['config'].copy()
    config.update(train=False, resume_bundle=None, initial_bundle=str(bundle),
                  base_model_path=str(project_root / 'models/Qwen2.5-7B'),
                  encoder_path=str(project_root / 'models/vbts_encoder/vbts_encoder.pt'),
                  videomae_model_name=str(project_root / 'configs/videomae'))
    llm, tokenizer, _, _ = server_support.load_llm_and_tokenizer(
        config, ['<video_start>', '<video_end>', '<video>'])
    model = MultimodalLLMForCausalLM(tokenizer, config['videomae_model_name'],
                                    768, 512, llm, False, 'cuda:0')
    model.encoder.to(device='cuda:0', dtype=torch.bfloat16)
    model.project.to(device='cuda:0', dtype=torch.bfloat16)
    server_support.load_encoder(model, config)
    model.project.load_state_dict(torch.load(Path(bundle) / 'project.pt', map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False).eval()
    processor = VideoMAEImageProcessor.from_pretrained(config['videomae_model_name'], local_files_only=True)
    return model, tokenizer, processor


def generate(model, tokenizer, processor, videos, question, max_new_tokens):
    if '<video>' not in question:
        markers = '<video>' if len(videos) == 1 else ', '.join(f'{chr(97+index)}) <video>' for index in range(len(videos)))
        question = question.rstrip() + ' ' + markers
    if question.count('<video>') != len(videos):
        raise ValueError('The number of <video> markers must match the video files')
    question = question.replace('<video>', '<video_start><video><video_end>')
    chunks = ['USER', ': ', PREAMBLE] + re.split(r'(<video>)', question) + ['\n', 'ASSISTANT: ']
    pixels, indices = [], []
    for video in videos:
        values, selected = get_frames_videomae(str(video), processor, max_length=16, return_indices=True)
        pixels.append(values)
        indices.append(torch.tensor(selected, dtype=torch.long))
    started = time.monotonic()
    with torch.inference_mode():
        embeddings, mask = model.build_generation_inputs(
            chunks, torch.stack(pixels).unsqueeze(0), torch.stack(indices).unsqueeze(0))
        output = model.llm.generate(inputs_embeds=embeddings, attention_mask=mask,
                                    do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
                                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    ids = output[0].tolist()
    return dict(videos=[str(path) for path in videos], question=question,
                generation=tokenizer.decode(ids, skip_special_tokens=True), token_ids=ids,
                ended_with_eos=bool(ids and ids[-1] == tokenizer.eos_token_id),
                seconds=round(time.monotonic()-started, 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--video', type=Path, nargs='+', required=True)
    parser.add_argument('--question')
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 120 if len(args.video) == 1 else 220
    if args.question is None:
        args.question = ('Describe the physical properties of the object in the video <video>.'
                         if len(args.video) == 1 else
                         'Describe the physical properties of each object shown in these tactile videos.')
    if not 1 <= len(args.video) <= 3 or not 1 <= args.max_new_tokens <= 512:
        parser.error('Use 1 to 3 videos and 1 to 512 generated tokens')
    for path in args.video:
        if not path.is_file():
            parser.error(f'Video file not found: {path}')
    model, tokenizer, processor = load_model(args.bundle.resolve(), args.project_root.resolve())
    result = generate(model, tokenizer, processor, args.video, args.question, args.max_new_tokens)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        server_support.write_json(args.output, result)


if __name__ == '__main__':
    main()
