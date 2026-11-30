"""Verify a complete isolated experiment without launching GPU training."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_boss17_pipeline_isolates_cache_handoffs_and_outputs(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/train_boss17.sh'
    (tmp_path / 'checkpoints').mkdir()
    # A prior cold experiment must not override this run's input or eval settings.
    (tmp_path / 'checkpoints/v2feat_cold_trial_continuation.env').write_text('exit 91\n')
    fake = tmp_path / 'python'
    fake.write_text(
        f'#!{sys.executable}\n'
        'import json,os,pathlib,sys\n'
        'args=sys.argv[1:]\n'
        'if args[0]=="-c":sys.exit(0)\n'
        'with open(os.environ["CAPTURE_FILE"],"a") as f:f.write(json.dumps(args)+"\\n")\n'
        'for flag in ("--out","--best-out"):\n'
        ' if flag in args:\n'
        '  p=pathlib.Path(args[args.index(flag)+1]);p.parent.mkdir(parents=True,exist_ok=True);p.touch()\n'
    )
    fake.chmod(0o755)
    capture = tmp_path / 'calls.jsonl'
    env = dict(os.environ, ROOT_DIR=str(tmp_path), RUN_ID='trial',
               PYTHON_BIN=str(fake), CAPTURE_FILE=str(capture),
               BC_DATASET_CACHE='data/old_all_boss_cache.pt',
               NORMAL_INIT_CKPT='checkpoints/old_model.pt')
    subprocess.run(['bash', str(script), 'all'], env=env, check=True, capture_output=True, text=True)
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == 4
    arg = lambda call, key: call[call.index(key) + 1]
    assert [arg(c, '--modes') for c in calls] == ['1-8', 'tier2', 'tier3', 'tier4']
    assert arg(calls[0], '--dataset-cache') == 'data/boss17_trial_bc.pt'
    assert [arg(c, '--init-ckpt') for c in calls[1:]] == [
        'checkpoints/boss17_trial_bc.pt', 'checkpoints/boss17_trial_normal_best.pt',
        'checkpoints/boss17_trial_hard_best.pt',
    ]
    assert [arg(c, '--updates') for c in calls[1:]] == ['360', '240', '500']
    assert all(arg(c, '--out').startswith('checkpoints/boss17_trial_') for c in calls)
    again = subprocess.run(['bash', str(script), 'all'], env=env, capture_output=True, text=True)
    assert again.returncode != 0
    assert 'choose a new RUN_ID' in again.stderr
    assert len(capture.read_text().splitlines()) == 4
