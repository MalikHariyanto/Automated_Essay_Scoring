"""Synthetic CPU checks for the E31 T4 control; not pretrained GPU results."""
import ast
import hashlib
import json
from types import SimpleNamespace

import pytest
from test_reset_e33_trait_gate import FOLDER, ROOT, E31, cells, run_five_fold_fixture

E36 = FOLDER / 'AES_Reset_E36_S3_PerTrait_EMA_T4_Control.ipynb'


def test_model_recipe_preserved_and_t4_checked():
    before, after = cells(E31), cells(E36)
    for role in ['definition:SingleScoreModel', 'definition:Engine', 'hyperparameters',
                 'definition:optimizer_groups', 'definition:make_split', 'bge_execute', 'metrics']:
        assert before[role] == after[role]
    node = next(n for n in ast.parse(after['prepare']).body if isinstance(n, ast.FunctionDef))
    ns = {'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                    get_device_name=lambda: 'NVIDIA L4'))}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 't4_guard', 'exec'), ns)
    with pytest.raises(RuntimeError, match='T4'):
        ns['require_t4_for_control']()
    ns['torch'].cuda.get_device_name = lambda: 'Tesla T4'
    ns['require_t4_for_control']()
    n = json.loads(E36.read_text()); fp=n['metadata']['aes_standalone']['code_sha256']
    code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']); assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E36_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E36.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E36.name).read_bytes()


def test_real_engine_five_folds_ema_amp_audit_and_zip(tmp_path):
    run_five_fold_fixture(tmp_path, E36, real_engine=True)
