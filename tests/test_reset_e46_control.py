"""E46 is a fresh E41-equivalent student; no teacher or auxiliary gradients."""
import ast,hashlib,json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,run_five_fold_fixture
E41=FOLDER/'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
E45=FOLDER/'AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb'
E46=FOLDER/'AES_Reset_E46_S3_Kontrol_Tanpa_Pairwise_GPU.ipynb'


def test_student_and_protocol_identical_no_teacher_dependency():
    a,b,c=cells(E41),cells(E45),cells(E46)
    for role in ('definition:SingleScoreModel','definition:Engine','definition:optimizer_groups','definition:make_model','definition:make_split','metrics','rubric_settings','rubric_validation','rubric_bge_execute'):
        expected=a[role] if role.startswith('rubric') else a[role].replace('E41','E46').replace('e41','e46')
        assert c[role]==expected
    assert 'teacher_execute' not in c and 'pairwise_helpers' not in c
    code='\n'.join(c.values())
    assert 'LocalPairTeacher' not in code and 'AutoModelForCausalLM' not in code and 'pairwise_backward' not in code
    fit=c['definition:fit'].replace("    if cfg['pairwise_weight']!=0 or cfg['teacher_enabled'] or cfg['pairwise_enabled']:\n        raise ValueError('E46harus kontrol tanpa teacher/pairwise.')\n",'')
    fit=fit.replace('        row.update(pair_loss_mean=0.,pair_loss_contribution=0.,pair_updates=0,pair_unique=0)\n','')
    fit=fit.replace("'teacher_executed':False,'pairwise_enabled':False,",'')
    assert fit==a['definition:fit'].replace('E41','E46').replace('e41','e46')
    n=json.loads(E46.read_text());fp=n['metadata']['aes_standalone']['code_sha256']
    code='\n'.join(v['source'].replace(fp,'__RESET_E46_CODE_SHA256__') for v in n['cells'] if v['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==fp
    assert E46.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E46.name).read_bytes()
    assert all(not v['outputs'] and v['execution_count'] is None for v in n['cells'] if v['cell_type']=='code')


@pytest.mark.parametrize('gpu',['NVIDIA A100-SXM4-40GB','NVIDIA L4','Tesla T4'])
def test_gpu_accepts_a100_l4_t4(gpu):
    node=next(n for n in ast.parse(cells(E46)['prepare']).body if isinstance(n,ast.FunctionDef) and n.name=='require_cuda_for_e46')
    ns={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda *a:gpu)),'E45_GPU_USER_REPORTED':'A100'}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'gpu_guard','exec'),ns)
    assert ns['require_cuda_for_e46']()==gpu
    ns['torch'].cuda.is_available=lambda:False
    with pytest.raises(RuntimeError):ns['require_cuda_for_e46']()


def test_five_fold_control_matches_e41_and_final_zip(tmp_path):
    (tmp_path/'e41').mkdir();(tmp_path/'e46').mkdir()
    torch.manual_seed(889);old=run_five_fold_fixture(tmp_path/'e41',E41,real_engine=True)
    torch.manual_seed(889);new=run_five_fold_fixture(tmp_path/'e46',E46,real_engine=True)
    for number in range(1,6):
        for option in ('A','B'):
            a=old['fold_results'][number]['checkpoints'][option]
            b=new['fold_results'][number]['checkpoints'][option]
            assert a['epoch']==b['epoch']
            np.testing.assert_array_equal(a['prediction'],b['prediction'])
        info=new['fold_results'][number]['training']
        assert not info['teacher_executed'] and not info['pairwise_enabled']
    new.update(model_stage_ready=lambda *a:True,display=lambda *a:None)
    exec(cells(E46)['final_report'],new)
    assert (tmp_path/'e46/Hasil_AES_Reset_E46_Validasi_04_05.zip').is_file()
