"""E45 leakage, teacher filtering, student gradients and actual export checks (CPU fixtures)."""
import copy
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture
E41=FOLDER/'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
E45=FOLDER/'AES_Reset_E45_S3_LLM_Pairwise_Lokal_GPU.ipynb'


def data():
    return SimpleNamespace(rows=[{'question':'Soal'+str(i%2),'reference':'Kunci'} for i in range(14)],
        texts=['Jawaban'+str(i) for i in range(14)],y=np.array([[1+i%4,1+i%2,1+(i//2)%2,1+(i//3)%2] for i in range(14)]))


def settings():
    return dict(teacher_model='FIXTURE',teacher_revision='fixture',teacher_max_tokens=4096,
        teacher_pairs_per_trait=8,teacher_min_confidence=.75)


def test_candidates_training_only_prompt_no_labels_and_validation_poisoning(tmp_path):
    ns=namespace(E45);b=data();train=list(range(10));names=['isi','organisasi','kebahasaan','mekanik'];rubrics={n:'Rubrik '+n for n in names}
    pairs=ns['pair_candidates'](b,train,45,8)
    assert pairs and all(p['a'] in train and p['b'] in train for p in pairs)
    identity=ns['teacher_contract'](b,train,rubrics,settings(),pairs)
    prompt=ns['pair_prompt'](b,pairs[0],rubrics,names)
    assert 'labels' not in prompt and 'email' not in prompt
    assert json.loads(prompt.split('\n',1)[1])['rubrik']==rubrics[names[pairs[0]['trait_index']]]
    b.y[10:]=999;b.texts[10:]='VALIDATION POISON'
    assert pairs==ns['pair_candidates'](b,train,45,8)
    assert identity==ns['teacher_contract'](b,train,rubrics,settings(),pairs)
    with pytest.raises(ValueError):ns['validate_pair_records']([{'a':0,'b':12,'trait_index':0,'sign':1}],train,b)
    with pytest.raises(ValueError):ns['validate_pair_records']([{'a':0,'b':1,'trait_index':0,'sign':1}],train,b)


def test_filter_swap_confidence_invalid_and_too_long():
    f=namespace(E45)['filter_pair'];a={'status':'ok','p_A':.95,'p_B':.05};b={'status':'ok','p_A':.05,'p_B':.95}
    assert f(a,b,.75)==('accepted',1)
    assert f(b,a,.75)==('accepted',-1)
    assert f(a,a,.75)[0]=='order_inconsistent'
    assert f({'status':'ok','p_A':.6,'p_B':.4},b,.75)[0]=='low_confidence'
    assert f(a,{'status':'too_long'},.75)[0]=='too_long'
    with pytest.raises(ValueError):f({'status':'ok','p_A':float('nan'),'p_B':.1},b,.75)


def test_teacher_cache_and_zero_coverage_fail_closed(tmp_path,capsys):
    ns=namespace(E45);b=data();cfg=settings();names=['isi','organisasi','kebahasaan','mekanik'];rubrics={n:'rubrik' for n in names};train=list(range(10))
    class Teacher:
        metadata={'model':'FIXTURE','resolved_commit':'fixture'}
        def __init__(self,cfg):self.closed=False
        def score(self,prompt):
            p=json.loads(prompt.split('\n',1)[1]);left=p['jawaban_A']>p['jawaban_B']
            return {'status':'ok','p_A':.99 if left else .01,'p_B':.01 if left else .99}
        def close(self):self.closed=True
    p=tmp_path/'fold.json'
    result=ns['prepare_teacher_fold'](b,train,rubrics,names,cfg,45,p,Teacher)
    assert result['pairs'] and sum(r['accepted'] for r in result['summary'])==len(result['pairs'])
    def forbidden(cfg):raise AssertionError('Cache must not load a teacher')
    assert ns['prepare_teacher_fold'](b,train,rubrics,names,cfg,45,p,forbidden)==result
    with pytest.raises(ValueError):ns['prepare_teacher_fold'](b,train,rubrics,names,{**cfg,'teacher_min_confidence':.8},45,p,forbidden)
    class ConstantTeacher(Teacher):
        def score(self,prompt):return {'status':'ok','p_A':.99,'p_B':.01}
    with pytest.raises(RuntimeError,match='Tidak ada pasangan'):ns['prepare_teacher_fold'](b,train,rubrics,names,cfg,45,tmp_path/'zero.json',ConstantTeacher)
    assert 'order_inconsistent' in capsys.readouterr().out
    with pytest.raises(ValueError,match='Cache teacher nol pasangan'):
        ns['prepare_teacher_fold'](b,train,rubrics,names,cfg,45,tmp_path/'zero.json',forbidden)
    assert 'tanpa mengulang inference' in capsys.readouterr().out


def test_two_pass_pair_gradient_equals_full_pair_autograd_and_preserves_mode():
    ns=namespace(E45)
    class Engine:
        def __init__(self):self.model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Sigmoid());self.x=torch.randn(2,3)
        def forward(self,ids):return self.model(self.x[ids])
    engine=Engine();other=copy.deepcopy(engine);coefficient=.02;temperature=.25
    p=other.forward([0,1]);loss=coefficient*torch.nn.functional.softplus(-(p[0,2]-p[1,2])/temperature);loss.backward()
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    state=torch.random.get_rng_state()
    value,contribution=ns['pairwise_backward'](engine,{'a':0,'b':1,'trait_index':2,'sign':1},coefficient,temperature,scaler,torch.float32,False)
    assert engine.model.training and torch.equal(state,torch.random.get_rng_state())
    assert np.isclose(contribution,loss.item())
    for a,b in zip(engine.model.parameters(),other.model.parameters()):torch.testing.assert_close(a.grad,b.grad)
    before=engine.model[0].weight.clone();torch.optim.SGD(engine.model.parameters(),lr=.1).step()
    assert not torch.equal(before,engine.model[0].weight)


def test_actual_qwen_backbone_scoring_without_download(monkeypatch):
    import transformers
    from transformers import Qwen2Config,Qwen2ForCausalLM
    ns=namespace(E45)
    config=Qwen2Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2)
    config._commit_hash='TECHNICAL_FIXTURE'
    model=Qwen2ForCausalLM(config).eval()
    class Tokenizer:
        pad_token_id=0
        eos_token_id=31
        def encode(self,s,**kwargs):return [1 if s=='A' else 2]
        def apply_chat_template(self,*args,**kwargs):return [3,4,5,6]
        def decode(self,ids,**kwargs):return 'x'*len(ids)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM,'from_pretrained',lambda *a,**k:model)
    teacher=ns['LocalPairTeacher'](settings(),device='cpu');result=teacher.score('Fixture')
    assert result['status']=='invalid_decision'
    assert np.isclose(result['initial_p_A']+result['initial_p_B'],1)
    assert 1<=result['generated_tokens']<=128
    assert teacher.metadata['resolved_commit']=='TECHNICAL_FIXTURE'
    teacher.cfg['teacher_max_tokens']=2;assert teacher.score('Fixture')['status']=='too_long'
    teacher.close()


def test_generated_choice_parser_and_space_token_probabilities():
    ns=namespace(E45)
    parse=ns['decision_span']
    assert parse('Jawaban pertama lebih relevan.\nPILIHAN: A') is not None
    for text in ['B','PILIHAN: C','PILIHAN: A\nPILIHAN: B','PILIHAN: A\nTeks lain']:
        assert parse(text) is None
    class Tokenizer:
        vocabulary={1:'Alasan.\nPILIHAN:',2:' A',3:' B'}
        def decode(self,ids,**kwargs):return ''.join(self.vocabulary[i] for i in ids)
        def encode(self,text,**kwargs):return [{' A':2,' B':3}[text]]
    teacher=object.__new__(ns['LocalPairTeacher'])
    teacher.tokenizer=Tokenizer()
    text=teacher.tokenizer.decode([1,2])
    result=teacher._decision_probabilities([1,2],text,parse(text),[{2:-5.,3:5.},{2:5.,3:-5.}])
    # Position-zero strongly prefers B, but the generated final choice confidently selects A.
    assert result['p_A']>.99 and result['p_B']<.01
    record={'status':'ok','choice':'A',**result}
    reverse={'status':'ok','choice':'B','p_A':result['p_B'],'p_B':result['p_A']}
    assert ns['filter_pair'](record,reverse,.75)==('accepted',1)
    assert ns['filter_pair']({**record,'choice':'B'},reverse,.75)[0]=='invalid_decision'
    assert ns['filter_pair'](record,{'status':'invalid_decision'},.75)[0]=='invalid_decision'


def test_teacher_reads_generated_final_token_instead_of_first_token():
    ns=namespace(E45)
    class Tokenizer:
        eos_token_id=7
        vocabulary={1:'A',2:'B',3:'Alasan.\nPILIHAN:',4:' A',5:' B',6:'\n',7:''}
        def apply_chat_template(self,*args,**kwargs):return [6,6]
        def decode(self,ids,**kwargs):return ''.join(self.vocabulary[i] for i in ids)
        def encode(self,text,**kwargs):
            if text=='\nA':return [6,1]
            if text=='\nB':return [6,2]
            return [{v:k for k,v in self.vocabulary.items()}[text]]
    class Backbone:
        steps=0
        def __call__(self,input_ids,attention_mask,past_key_values,use_cache):
            assert use_cache and attention_mask.shape[1]==2+self.steps
            assert input_ids.shape[1]==(2 if self.steps==0 else 1)
            record=SimpleNamespace(last_hidden_state=torch.tensor([[[float(self.steps)]]]),past_key_values=())
            self.steps+=1
            return record
    def head(hidden):
        values=torch.full((1,8),-10.)
        if int(hidden[0,0])==0:values[0,1]=-5.;values[0,2]=5.;values[0,3]=9.
        else:values[0,4]=8.;values[0,5]=-8.
        return values
    teacher=object.__new__(ns['LocalPairTeacher'])
    teacher.cfg=settings();teacher.device='cpu';teacher.tokenizer=Tokenizer();teacher.option_ids=[1,2]
    teacher.model=SimpleNamespace(model=Backbone(),lm_head=head)
    result=teacher.score('TECHNICAL FIXTURE ONLY')
    assert result['status']=='ok' and result['choice']=='A'
    assert result['initial_p_A']<.01 and result['p_A']>.99
    assert result['generated_tokens']==2


@pytest.mark.parametrize('complete_traits',[False,True])
def test_zero_preflight_stops_early_and_preserves_audit(tmp_path,complete_traits):
    ns=namespace(E45);b=data();names=['isi','organisasi','kebahasaan','mekanik']
    if complete_traits:b.y[:,1]=b.y[:,2]
    expected=8 if complete_traits else 6
    class Teacher:
        metadata={'model':'FIXTURE','resolved_commit':'fixture'}
        calls=0
        closed=False
        def __init__(self,cfg):pass
        def score(self,prompt):
            Teacher.calls+=1
            return {'status':'ok','choice':'B','p_A':.01,'p_B':.99,'initial_p_A':.01,'initial_p_B':.99}
        def close(self):Teacher.closed=True
    path=tmp_path/'preflight.json'
    with pytest.raises(RuntimeError,match=f'preflight {expected}'):
        ns['prepare_teacher_fold'](b,list(range(10)),{n:'rubrik' for n in names},names,settings(),45,path,Teacher)
    result=json.loads(path.read_text())
    assert Teacher.calls==2*expected and Teacher.closed
    assert result['phase']=='preflight_rejected' and len(result['candidate_audit'])==expected
    assert [r['candidates'] for r in result['summary']]==([2,2,2,2] if complete_traits else [2,0,2,2])
    assert all(r['order_inconsistent']==r['candidates'] for r in result['summary'])


def test_resume_after_preflight_skips_completed_pairs(tmp_path):
    ns=namespace(E45);b=data();names=['isi','organisasi','kebahasaan','mekanik']
    b.y[:,1]=b.y[:,2]
    class Teacher:
        metadata={'model':'FIXTURE','resolved_commit':'fixture'}
        calls=0
        interrupt=True
        closed=False
        def __init__(self,cfg):pass
        def score(self,prompt):
            Teacher.calls+=1
            if Teacher.interrupt and Teacher.calls==17:raise RuntimeError('fixture interruption')
            p=json.loads(prompt.split('\n',1)[1]);left=p['jawaban_A']>p['jawaban_B']
            return {'status':'ok','p_A':.99 if left else .01,'p_B':.01 if left else .99}
        def close(self):Teacher.closed=True
    path=tmp_path/'resume.json';train=list(range(10));rubrics={n:'rubrik' for n in names}
    with pytest.raises(RuntimeError,match='fixture interruption'):
        ns['prepare_teacher_fold'](b,train,rubrics,names,settings(),45,path,Teacher)
    assert Teacher.closed and json.loads(path.read_text())['phase']=='preflight_passed'
    Teacher.calls=0;Teacher.interrupt=False
    result=ns['prepare_teacher_fold'](b,train,rubrics,names,settings(),45,path,Teacher)
    assert result['phase']=='complete'
    assert Teacher.calls==2*(len(result['candidate_audit'])-8)
    assert len(result['pairs'])==len(result['candidate_audit'])


def test_standalone_protocol_fingerprint_and_teacher_precedes_bge():
    a,b=cells(E41),cells(E45)
    for role in ('definition:SingleScoreModel','definition:make_model','definition:optimizer_groups','definition:make_split','metrics','rubric_settings','rubric_validation','rubric_bge_execute','definition:Engine'):
        expected=a[role] if role.startswith('rubric') else a[role].replace('E41','E45').replace('e41','e45')
        assert b[role]==expected
    assert list(b).index('teacher_execute')<list(b).index('bge_execute')<list(b).index('fold_1')
    n=json.loads(E45.read_text());fp=n['metadata']['aes_standalone']['code_sha256']
    code='\n'.join(c['source'].replace(fp,'__RESET_E45_CODE_SHA256__') for c in n['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==fp
    assert E45.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E45.name).read_bytes()
    assert all(not c['outputs'] and c['execution_count'] is None for c in n['cells'] if c['cell_type']=='code')
    assert 'cosine_similarity(' not in code


def test_real_engine_five_fold_teacher_cache_ema_and_zip(tmp_path):
    ns=run_five_fold_fixture(tmp_path,E45,real_engine=True)
    ns.update(model_stage_ready=lambda *a:True,display=lambda *a:None)
    exec(cells(E45)['final_report'],ns)
    assert (tmp_path/'Hasil_AES_Reset_E45_Validasi_04_05.zip').is_file()


def test_teacher_execution_cell_progress_order_and_revision_consistency(tmp_path):
    ns=namespace(E45);b=data();cfg={**settings(),'seed':44}
    class Teacher:
        metadata={'model':'FIXTURE','resolved_commit':'FIXTURE'}
        def __init__(self,cfg):pass
        def score(self,prompt):
            r=json.loads(prompt.split('\n',1)[1]);p=.99 if r['jawaban_A']>r['jawaban_B'] else .01
            return {'status':'ok','p_A':p,'p_B':1-p}
        def close(self):pass
    original=ns['prepare_teacher_fold']
    ns.update(bundle=b,cfg=cfg,manifest={'folds':[{'fold':i,'train':list(range(10))} for i in range(1,6)]},
        rubric_texts={name:'rubrik' for name,*_ in ns['TRAITS']},output=tmp_path,
        model_stage_ready=lambda *a:True,display=lambda *a:None,release=lambda:None,
        prepare_teacher_fold=lambda *a,**k:original(*a,**k,teacher_factory=Teacher))
    exec(cells(E45)['teacher_execute'],ns)
    assert set(ns['teacher_data'])==set(range(1,6))
    assert all(r['pairs'] for r in ns['teacher_data'].values())
