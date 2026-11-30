"""Check the inherited cold-run handoff without starting any training processes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("config_run", [None, "cold04", "other_run"])
def test_pending_cold_continuation_applies_only_matching_run_config(tmp_path, config_run):
    launcher = Path(__file__).resolve().parents[1] / "scripts/train_server_5m_v2.sh"
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    prefix = "checkpoints/v2feat_cold_cold04"
    for kind in ("last", "best"):
        (tmp_path / f"{prefix}_easy_{kind}.pt").touch()
    if config_run:
        (checkpoints / f"v2feat_cold_{config_run}_continuation.env").write_text(
            f'export NORMAL_INIT_CKPT="{prefix}_easy_last.pt"\n'
            'export EVAL_TEMP=1.0\nexport EVAL_BREAK_CYCLES=0\n'
        )
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '-c': sys.exit(0)\n"
        "with open(os.environ['CAPTURE_FILE'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "for flag in ('--out', '--best-out'):\n"
        "    pathlib.Path(args[args.index(flag) + 1]).touch()\n"
    )
    fake_python.chmod(0o755)
    capture = tmp_path / "commands.jsonl"
    env = dict(os.environ, ROOT_DIR=str(tmp_path), RUN_ID="cold04", DEVICE="cuda:1",
               PYTHON_BIN=str(fake_python), CAPTURE_FILE=str(capture), EVAL_TEMP="0.0",
               EVAL_BREAK_CYCLES="0", NORMAL_INIT_CKPT=f"{prefix}_easy_best.pt",
               HARD_INIT_CKPT=f"{prefix}_normal_best.pt", ABYSS_INIT_CKPT=f"{prefix}_hard_best.pt",
               NORMAL_CKPT=f"{prefix}_normal_last.pt", NORMAL_BEST_CKPT=f"{prefix}_normal_best.pt",
               HARD_CKPT=f"{prefix}_hard_last.pt", HARD_BEST_CKPT=f"{prefix}_hard_best.pt",
               ABYSS_CKPT=f"{prefix}_abyss_last.pt", ABYSS_BEST_CKPT=f"{prefix}_abyss_best.pt",
               PPO_BAND_DIVERSITY_COEF="0.001", LOG_FILE=str(tmp_path / "train.log"))
    subprocess.run(["bash", str(launcher), "ppo"], env=env, check=True, capture_output=True, text=True)
    calls = [json.loads(row) for row in capture.read_text().splitlines()]
    assert len(calls) == 3
    def argument(call, flag):
        return call[call.index(flag) + 1]
    applied = config_run == "cold04"
    assert [argument(call, "--modes") for call in calls] == ["tier2", "tier3", "tier4"]
    assert [argument(call, "--init-ckpt") for call in calls] == [
        f"{prefix}_easy_{'last' if applied else 'best'}.pt",
        f"{prefix}_normal_best.pt", f"{prefix}_hard_best.pt",
    ]
    for call in calls:
        assert argument(call, "--eval-temp") == ("1.0" if applied else "0.0")
        assert argument(call, "--device") == "cuda:1"
        assert argument(call, "--band-diversity-coef") == "0.001"
        assert "--no-break-cycles" in call
