"""Technical controls for E34, not pretrained research results."""
import ast
import hashlib
import json

import torch

from test_reset_e33_trait_gate import ROOT, FOLDER, E31, cells, namespace, run_five_fold_fixture

E34 = FOLDER / 'AES_Reset_E34_S3_PerTrait_EMA_NoInterTrait.ipynb'


def test_shared_initialization_rng_and_no_cross_trait_path():
    torch.set_num_threads(1)
    old, new = namespace(E31), namespace(E34)
    torch.manual_seed(44)
    control = old['PromptAwareHeads'](0.)
    state = torch.random.get_rng_state()
    torch.manual_seed(44)
    candidate = new['PromptAwareHeads'](0.)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not hasattr(candidate, 'trait_residual')
    for key, value in candidate.state_dict().items():
        assert torch.equal(value, control.state_dict()[key])
    assert sum(p.numel() for p in control.parameters()) - sum(p.numel() for p in candidate.parameters()) == 4096
    states = [torch.randn(3, 64, requires_grad=True) for _ in range(4)]
    torch.testing.assert_close(control.finish(states), candidate.finish(states), rtol=0, atol=0)
    # Changing another trait's state cannot change the first trait's output.
    changed = list(states)
    changed[1] = states[1] + 100
    torch.testing.assert_close(candidate.finish(states)[:, 0], candidate.finish(changed)[:, 0], rtol=0, atol=0)
    candidate.finish(states)[:, 0].sum().backward()
    assert states[0].grad.abs().sum() > 0
    assert all(s.grad is None or s.grad.abs().sum() == 0 for s in states[1:])


def test_recipe_split_and_ema_unchanged_and_fingerprint_valid():
    old, new = cells(E31), cells(E34)
    for role in ('hyperparameters', 'configuration_defaults', 'definition:fit',
                 'definition:Engine', 'definition:make_split', 'metrics', 'definition:optimizer_groups'):
        assert old[role] == new[role]
    assert 'weights =' not in new['definition:SingleScoreModel'].split('def finish(')[1].split('def prompt_answer_masks')[0]
    notebook = json.loads(E34.read_text())
    fp = notebook['metadata']['aes_standalone']['code_sha256']
    codes = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(cell['source'])
            assert cell['execution_count'] is None and cell['outputs'] == []
            codes.append(cell['source'].replace(fp, '__RESET_E34_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(codes).encode()).hexdigest() == fp
    assert E34.read_bytes() == (ROOT / 'eksperimen/03_tiga_input_multi_trait/notebooks' / E34.name).read_bytes()


def test_five_fold_training_ema_resume_and_export(tmp_path):
    run_five_fold_fixture(tmp_path, E34)
