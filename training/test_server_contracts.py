import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from server_support import (
    load_weight_bundle, restore_training_bundle, save_training_bundle,
    verify_optimizer_value, verify_split_records,
)


class TinyLanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(12, 4)
        self.output = torch.nn.Linear(4, 12, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.output


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.llm = TinyLanguageModel()
        self.project = torch.nn.Linear(4, 4)


class TinyTokenizer:
    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True)
        (Path(folder) / 'tokenizer_config.json').write_text('{}')


class ServerContracts(unittest.TestCase):
    def test_nested_quantization_state_is_compared_recursively(self):
        state = {'quant_state': (torch.tensor([1.0, 2.0]), {'blocksize': 256})}
        verify_optimizer_value(copy.deepcopy(state), state, 'optimizer')
        changed = copy.deepcopy(state)
        changed['quant_state'][0][0] = 3
        with self.assertRaises(ValueError):
            verify_optimizer_value(changed, state, 'optimizer')

    def test_every_video_in_comparison_must_belong_to_split(self):
        sample = [{}, {'video': ['apple_1.mp4', 'key_2.mp4']}, {'video': []}]
        with self.assertRaises(ValueError):
            verify_split_records([sample], {'apple'}, {'apple_1.mp4', 'key_2.mp4'})
        verify_split_records([sample], {'apple', 'key'}, {'apple_1.mp4', 'key_2.mp4'})

    def test_bundle_restores_untied_weights_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'train.json'
            data.write_text('[]')
            cfg = dict(stage='stage2', use_lora=False, model_revision='test',
                       train_files=[str(data)], seed=11,
                       llm_gradient_accumulation_steps=1, max_train_steps=2,
                       llm_lr=0.001, projection_lr=0.001, optimizer='adamw8bit',
                       video_token_start=9)
            model = TinyModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
            loss = model.project(model.llm.embed(torch.tensor([1, 2]))).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            saved = root / 'checkpoint'
            progress = dict(microsteps=1, optimizer_updates=1, losses=[float(loss.detach())], elapsed_seconds=2.0)
            save_training_bundle(saved, model, TinyTokenizer(), [optimizer], scheduler, progress, cfg)
            restored = TinyModel()
            load_weight_bundle(restored, saved, cfg)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
            restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer, T_max=2)
            state = restore_training_bundle(saved, restored, [restored_optimizer], restored_scheduler, cfg)
            self.assertEqual(state['microsteps'], 1)
            self.assertTrue(torch.equal(model.project.weight, restored.project.weight))
            self.assertTrue(torch.equal(model.llm.embed.weight, restored.llm.embed.weight))
            self.assertTrue(torch.equal(model.llm.output.weight[9:], restored.llm.output.weight[9:]))
            self.assertIsNot(restored.llm.embed.weight, restored.llm.output.weight)
            self.assertEqual(len(optimizer.state), len(restored_optimizer.state))
            for first, second in zip(optimizer.state.values(), restored_optimizer.state.values()):
                self.assertTrue(torch.equal(first['exp_avg'], second['exp_avg']))
                self.assertTrue(torch.equal(first['exp_avg_sq'], second['exp_avg_sq']))
            bad_cfg = copy.deepcopy(cfg)
            bad_cfg['seed'] = 12
            with self.assertRaises(ValueError):
                restore_training_bundle(saved, restored, [restored_optimizer], restored_scheduler, bad_cfg)
            with (saved / 'project.pt').open('ab') as handle:
                handle.write(b'corrupted')
            with self.assertRaises(ValueError):
                load_weight_bundle(restored, saved, cfg)


if __name__ == '__main__':
    unittest.main()
