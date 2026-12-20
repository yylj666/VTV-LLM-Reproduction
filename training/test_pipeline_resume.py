import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

import run_pipeline
from server_support import save_training_bundle
from test_server_contracts import TinyModel, TinyTokenizer


class PipelineResumeContracts(unittest.TestCase):
    def test_interrupted_phase_uses_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ('configs', 'logs', 'results', 'outputs'):
                (root / folder).mkdir()
            data = root / 'train.json'
            data.write_text('[]')
            config = dict(train=True, stage='stage2', model_revision='test', seed=0,
                          train_files=[str(data)], llm_gradient_accumulation_steps=1,
                          max_train_steps=2, llm_lr=0.001, projection_lr=0.001,
                          optimizer='adamw8bit', video_token_start=9)
            model = TinyModel()
            optimizer = torch.optim.AdamW(model.parameters())
            checkpoint = root / 'outputs/old_interrupted/checkpoint-000001'
            save_training_bundle(checkpoint, model, TinyTokenizer(), [optimizer], None,
                                 dict(microsteps=1, optimizer_updates=1, losses=[], elapsed_seconds=1.0), config)

            def finish(arguments, **options):
                saved_config = yaml.safe_load(Path(arguments[arguments.index('--config') + 1]).read_text())
                self.assertEqual(saved_config['resume_bundle'], str(checkpoint))
                result = dict(final_bundle=str(checkpoint), progress=dict(microsteps=2, optimizer_updates=2))
                Path(saved_config['result_file']).write_text(json.dumps(result))

            with patch.object(run_pipeline, 'ROOT', root), patch.object(run_pipeline, 'STATUS', root/'results/pipeline.json'), patch.object(run_pipeline, 'STATE', dict(completed=[])), patch.object(run_pipeline.subprocess, 'run', side_effect=finish):
                result = run_pipeline.execute('interrupted', config)
            self.assertEqual(result['progress']['microsteps'], 2)

    def test_completed_evaluation_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ('configs', 'logs', 'results'):
                (root / folder).mkdir()
            predictions = root / 'results/predictions.json'
            predictions.write_text('[{}]')
            result = dict(predictions=str(predictions), count=1)
            state = dict(completed=[dict(name='finished-eval', result=result)])
            with patch.object(run_pipeline, 'ROOT', root), patch.object(run_pipeline, 'STATUS', root/'results/pipeline.json'), patch.object(run_pipeline, 'STATE', state), patch.object(run_pipeline.subprocess, 'run', side_effect=AssertionError('Completed phase must not run again')):
                actual = run_pipeline.execute('finished-eval', dict(train=False))
            self.assertEqual(actual, result)


if __name__ == '__main__':
    unittest.main()
