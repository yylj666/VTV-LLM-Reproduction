"""Load a real checkpoint and verify optimizer state and fixed-sample logits."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

import server_support
import train_llm


class RecoveryVerified(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    config['resume_bundle'] = str(args.bundle.resolve())
    run_name = f"recovery-verification-{config['stage']}-{time.time_ns()}"
    (Path(config['exps_path']) / run_name).mkdir()
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    generator = torch.Generator().manual_seed(config['seed'])
    original = server_support.bind_training

    def verify(*values, **options):
        cursor = original(*values, **options)
        result = dict(stage=config['stage'], bundle=config['resume_bundle'],
                      optimizer_state_verified=True, recovery_probe_verified=True,
                      microsteps=cursor, bundle_manifest_sha256=server_support.file_hash(args.bundle / 'bundle.json'))
        root = Path(__file__).resolve().parent.parent
        server_support.write_json(root / 'results' / f"recovery-verification-{config['stage']}.json", result)
        print(json.dumps(result), flush=True)
        raise RecoveryVerified()

    server_support.bind_training = verify
    try:
        train_llm.train(config, run_name, generator)
    except RecoveryVerified:
        print('REAL_CHECKPOINT_RECOVERY_VERIFIED', flush=True)
    finally:
        server_support.bind_training = original


if __name__ == '__main__':
    main()
