"""E43 fixture tests; no pretrained training or AES performance claims."""
import ast
import hashlib
import io
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from test_reset_e33_trait_gate import ROOT,FOLDER,cells,namespace,run_five_fold_fixture
E41=FOLDER/'AES_Reset_E41_S3_Distribusi_MSE_T4.ipynb'
E43=FOLDER/'AES_Reset_E43_S3_Empat_Jalur_Trait_T4.ipynb'


def tiny_layout(ns, device='cpu', left=False):
    detail={'content_tokens':3,'starts':[0,1],'answer_positions':[[1,2],[1,2]],'segments':[['context','a','a','special']]*2}
    return ns['answer_structure']([detail],[([3,4,5],[0,1,1],2)],6,'left' if left else 'right',device)


def test_features_sentence_parser_and_train_only_scaler():
    ns=namespace(E43)
    for text in ['Kata', '!!!', 'Dr. Budi membaca 3.14 buku. Ia setuju!', 'S.Pd. mengunjungi https://contoh.id.\nKalimat baru.', '“Halo!” Ia menjawab.\n\nSelesai', '1. Butir pertama\n2. Butir kedua', 'é Ā 😀 akhir.', '  \tBudi   budi,budi!! ']:
        spans=ns['sentence_spans'](text);assert all(0<=a<b<=len(text) for a,b in spans)
        values=ns['surface_features'](text);assert values.shape==(18,) and np.isfinite(values).all()
    assert len(ns['sentence_spans']('Dr. Budi membaca 3.14 buku. Ia setuju!'))==2
    assert ns['surface_features']('budi')[8]==1 and ns['surface_features']('Budi')[8]==0
    assert ns['surface_features']('https://contoh.id 3.14 S.Pd.')[15]==0
    with pytest.raises(ValueError):ns['surface_features']('  ')
    texts=['Satu kalimat.', 'Kedua memiliki beberapa kata!', 'UNSEEN '*1000]
    m,s=ns['fit_surface_statistics'](texts,[0,1]);texts[2]='Completely changed validation text!'
    m2,s2=ns['fit_surface_statistics'](texts,[0,1]);np.testing.assert_array_equal(m,m2);np.testing.assert_array_equal(s,s2)
    assert (s>0).all()
    with pytest.raises(ValueError):ns['fit_surface_statistics'](texts,[0,0])


def test_overlap_dedup_padding_mask_and_sentence_order():
    torch.set_num_threads(1);ns=namespace(E43)
    hidden=torch.full((2,6,768),10000.)
    hidden[0,1]=10;hidden[0,2]=20;hidden[1,1]=40;hidden[1,2]=50
    layout=tiny_layout(ns);u=ns['unique_answer_vectors'](hidden,layout)
    torch.testing.assert_close(u[:,0],torch.tensor([10.,30.,50.]))
    pooled=ns['average_groups'](u,layout['essay_index'],1);assert pooled[0,0]==30
    shifted=torch.full_like(hidden,-10000);shifted[:,3:5]=hidden[:,1:3]
    torch.testing.assert_close(ns['unique_answer_vectors'](shifted,tiny_layout(ns,left=True)),u)
    # Three unequal sentence vectors: reversing order changes BiGRU but not token mean.
    h=torch.randn(1,6,768);detail={'content_tokens':6,'starts':[0],'answer_positions':[list(range(6))],'segments':[['a']*6]}
    ordered=ns['answer_structure']([detail],[([3]*6,[0,0,1,1,2,2],3)],6,'right','cpu')
    reverse=dict(ordered,sentence_index=2-ordered['sentence_index'])
    module=ns['TraitSpecificResiduals']().eval()
    with torch.no_grad():
        for layer in [module.isi_output,module.org_output,module.language[-1],module.mechanics[-1]]:layer.weight.normal_(0,.02)
    surface=torch.randn(1,18)
    torch.testing.assert_close(module('isi',h,ordered,surface,1),module('isi',h,reverse,surface,1))
    assert not torch.allclose(module('organisasi',h,ordered,surface,1),module('organisasi',h,reverse,surface,1))
    h2=torch.randn(2,6,768)
    recs=[([3]*6,[0,0,0,1,1,1],2),([3]*6,[0,0,1,1,2,2],3)]
    together=ns['answer_structure']([detail,detail],recs,6,'right','cpu')
    surfaces=torch.randn(2,18)
    batched=module('organisasi',h2,together,surfaces,2)
    for i in range(2):
        alone=ns['answer_structure']([detail],[recs[i]],6,'right','cpu')
        torch.testing.assert_close(batched[i:i+1],module('organisasi',h2[i:i+1],alone,surfaces[i:i+1],1),rtol=1e-5,atol=1e-6)
    changed=hidden.clone();changed[:,0]=9e6;changed[:,3:]=9e6
    torch.testing.assert_close(module('isi',hidden,layout,surface,1),module('isi',changed,layout,surface,1))
    with torch.autocast('cpu',dtype=torch.bfloat16):assert module('organisasi',h,ordered,surface,1).dtype==torch.float32
    hidden=hidden.requires_grad_();surface=surface.requires_grad_()
    loss=sum(module(t,hidden,layout,surface,1).square().mean() for t in ['isi','organisasi','kebahasaan','mekanik']);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters())
    assert surface.grad.abs().sum()>0


def test_initial_control_equivalence_parameter_groups_and_scaler_reload():
    torch.set_num_threads(1);a,b=namespace(E41),namespace(E43)
    class Encoder(nn.Embedding):
        config=SimpleNamespace(num_hidden_layers=4)
        def forward(self,input_ids,**kwargs):
            h=super().forward(input_ids);return SimpleNamespace(hidden_states=tuple(h*(1+i*.01) for i in range(5)))
    rubric=torch.nn.functional.normalize(torch.randn(4,1024),dim=1)
    torch.manual_seed(44);old=a['MultiTraitModel']('S3',Encoder(24,768),rubric_vectors=rubric).eval();rng=torch.random.get_rng_state()
    torch.manual_seed(44);new=b['MultiTraitModel']('S3',Encoder(24,768),rubric_vectors=rubric).eval()
    assert torch.equal(rng,torch.random.get_rng_state())
    for k,v in old.state_dict().items():torch.testing.assert_close(new.state_dict()[k],v,rtol=0,atol=0)
    assert sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())==126016
    windows={'input_ids':torch.arange(8)[None,:],'attention_mask':torch.ones(1,8,dtype=torch.long)}
    question=torch.tensor([[1,0,0,0,0,0,0,0]],dtype=torch.bool);answer=~question;answer[:,7]=False
    detail={'content_tokens':6,'starts':[0],'answer_positions':[[1,2,3,4,5,6]],'segments':[['q']+['a']*6+['s']]}
    structure=b['answer_structure']([detail],[([3]*6,[0,0,1,1,2,2],3)],8,'right','cpu')
    args=dict(windows=windows,mapping=torch.tensor([0]),n_essays=1,bge=torch.randn(1,1024),question_mask=question,answer_mask=answer)
    surface=torch.as_tensor(b['surface_features']('Satu kalimat. Dua kalimat! Tiga.')[None,:])
    torch.testing.assert_close(old(**args),new(**args,structure=structure,surface=surface),rtol=0,atol=0)
    cfg=dict(s3_encoder_lr=5e-6,projection_lr=1e-4,s3_mlp_lr=1e-4,s3_layers_lr=1e-4,rubric_lr=3e-5,trait_module_lr=3e-5)
    groups=b['optimizer_groups'](new,cfg);ids=[id(p)for g in groups for p in g['params']]
    assert len(ids)==len(set(ids))==sum(p.requires_grad for p in new.parameters())
    group=next(g for g in groups if g['name']=='trait_modules');assert sum(p.numel()for p in group['params'])==126016 and group['lr']==3e-5
    new.fit_surface_scaler(['Satu kata.', 'Tulisan berbeda!', 'Unseen'],[0,1])
    stream=io.BytesIO();torch.save(new.state_dict(),stream);stream.seek(0)
    torch.manual_seed(2);restored=b['MultiTraitModel']('S3',Encoder(24,768),rubric_vectors=rubric).eval()
    restored.load_state_dict(torch.load(stream,weights_only=True))
    torch.testing.assert_close(restored(**args,structure=structure,surface=surface),new(**args,structure=structure,surface=surface),rtol=0,atol=0)


def test_standalone_identity_and_preserved_protocol():
    a,b=cells(E41),cells(E43)
    for role in ['definition:make_model','definition:make_split','metrics','rubric_settings','rubric_validation','rubric_bge_execute','bge_execute']:
        assert a[role].replace('E41','E43').replace('e41','e43')==b[role]
    n=json.loads(E43.read_text());fp=n['metadata']['aes_standalone']['code_sha256'];code=[]
    for c in n['cells']:
        if c['cell_type']=='code':
            ast.parse(c['source']);assert c['outputs']==[] and c['execution_count'] is None
            code.append(c['source'].replace(fp,'__RESET_E43_CODE_SHA256__'))
    assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==fp
    assert E43.read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/E43.name).read_bytes()
    assert list(b).index('trait_offset_preflight') < list(b).index('bge_execute')
    assert list(b).index('fold_1')<list(b).index('fold_5')<list(b).index('final_report')


def test_real_engine_five_folds_ema_scaler_cache_and_export(tmp_path):
    run_five_fold_fixture(tmp_path,E43,real_engine=True)



def test_real_python_roberta_offsets_conversion_preserves_every_id(tmp_path):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import RobertaTokenizer
    ns=namespace(E43)
    corpus=['Soal: apa itu poster? Jawaban siswa: Café Indonesia. Kalimat kedua!']*3
    trained=ByteLevelBPETokenizer()
    trained.train_from_iterator(corpus,vocab_size=300,special_tokens=['<s>','<pad>','</s>','<unk>','<mask>'])
    trained.save_model(str(tmp_path))
    slow=RobertaTokenizer(vocab_file=str(tmp_path/'vocab.json'),merges_file=str(tmp_path/'merges.txt'))
    assert not slow.is_fast
    with pytest.raises(NotImplementedError):slow('Jawaban.',return_offsets_mapping=True)
    samples=['Café Indonesia. Kalimat kedua!','  spasi awal dan akhir  ','😀 é Ā\nJawaban siswa: benar?','<mask> bukan jawaban <s>!', 'poster '*100]
    for text in samples:
        ids,assignments,count=ns['token_sentence_ids'](text,slow)
        assert ids==slow.encode(text,add_special_tokens=False)
        assert len(ids)==len(assignments) and count>=1
    backend=slow._aes_e43_offsets_backend
    ns['token_sentence_ids']('Berikutnya.',slow);assert backend is slow._aes_e43_offsets_backend
    audit=ns['validate_development_offsets'](samples,[0,1,2,3,4],slow)
    assert audit['development_checked']==5 and audit['offset_mode']=='converted_slow_local'
    # A mismatching offset backend must never silently change encoder input IDs.
    class Wrong:
        def encode(self,*args,**kwargs):return SimpleNamespace(ids=[999999],offsets=[(0,1)])
    slow._aes_e43_offsets_backend=Wrong()
    with pytest.raises(ValueError,match='tidak cocok'):ns['token_sentence_ids']('poster',slow)


def test_real_slow_tokenizer_engine_five_folds_ema_cache_export(tmp_path):
    run_five_fold_fixture(tmp_path,E43,real_engine=True,slow_tokenizer=True)


def test_cuda_guard_accepts_l4_t4_and_rejects_missing_gpu(capsys):
    from types import SimpleNamespace
    source=cells(E43)['prepare']
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='require_cuda_for_e43')
    code=compile(ast.Module(body=[node],type_ignores=[]),'E43 CUDA guard','exec')
    for gpu in ['Tesla T4','NVIDIA L4']:
        ns={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda i:gpu))}
        exec(code,ns);assert ns['require_cuda_for_e43']()==gpu
        assert gpu in capsys.readouterr().out
    ns={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))}
    exec(code,ns)
    with pytest.raises(RuntimeError,match='CUDA'):ns['require_cuda_for_e43']()
