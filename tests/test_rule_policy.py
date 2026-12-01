"""Rule boundary tests: engine coordinates, deterministic decisions, isolation."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from stronghold_rules import RulePolicy


def opening():
    return {'phase':'INFO_CHECK','own':{},'pub':{'bondChoice':{'groups':[['ursusShip'],['lethaniaShip']]}},
            'actions':[{'t':'g.bondGroup','idx':0},{'t':'g.bondGroup','idx':1},{'t':'g.infoReady'}]}


def test_engine_coordinate_convention():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for parity with original engine')
    root = Path(__file__).resolve().parents[1]
    js = "import {rotateOffset} from './simulator/engine/server/sim/dir.js'; console.log(JSON.stringify(['RIGHT','UP','LEFT','DOWN'].map(d=>rotateOffset(1,2,d))))"
    expected = json.loads(subprocess.check_output([node,'--input-type=module','-e',js],cwd=root))
    assert [list(RulePolicy.rotated(1,2,d)) for d in ('RIGHT','UP','LEFT','DOWN')] == expected


@pytest.mark.parametrize('variant', ['v1', 'v2', 'v3', 'v4'])
def test_opening_and_action_order_invariance(variant):
    policy = RulePolicy(variant)
    f = opening()
    before = deepcopy(f)
    expected = f['actions'][policy.act(f)]
    assert expected == {'t':'g.bondGroup','idx':1}
    assert f == before
    f['actions'].reverse()
    assert f['actions'][policy.act(f)] == expected


def test_no_hidden_or_previous_state_dependency():
    policy = RulePolicy()
    f = opening()
    expected = f['actions'][policy.act(f)]
    # These fields are deliberately not part of the policy input contract.
    f.update(seed=999999,decision_id=12345,previous={'future':'poison'},detail={'rng':'poison'})
    assert f['actions'][policy.act(f)] == expected
    policy.act({'phase':'BAND_DRAFT','pub':{},'own':{},'actions':[{'t':'g.band','bandId':'band_bonus'}]})
    assert f['actions'][policy.act(f)] == expected


def test_no_torch_or_checkpoint_dependency():
    root = Path(__file__).resolve().parents[1]
    code = "import sys; from stronghold_rules import RulePolicy; RulePolicy(); assert 'torch' not in sys.modules; assert 'stronghold_rl' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],cwd=root,check=True)


def test_json_lines_endpoint():
    root = Path(__file__).resolve().parents[1]
    f = opening()
    request = json.dumps({'frame':f})+'\n'
    out = subprocess.check_output([sys.executable,'-m','stronghold_rules'],input=request*2,text=True,cwd=root)
    replies = [json.loads(line) for line in out.splitlines()]
    assert replies[0] == replies[1]
    assert replies[0]['action'] == f['actions'][replies[0]['action_key']]


def test_unknown_variant_fails_closed():
    with pytest.raises(ValueError):
        RulePolicy('neural_fallback')
