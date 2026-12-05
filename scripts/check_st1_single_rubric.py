"""Integration checks with real GitHub inputs and RANDOM tiny encoders, never research results."""
import ast,builtins,hashlib,importlib.util,json,os,subprocess,symtable,sys,tempfile,types,zipfile
from pathlib import Path
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/st1-test-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import single_rubric_st1 as m
from transformers import RobertaConfig,RobertaModel
ROOT=Path(__file__).resolve().parents[1]

class Tok:
    padding_side='right'
    def encode(self,text,add_special_tokens=False):return [ord(c)%230+5 for c in text]
    def __call__(self,text,**kwargs):return {'input_ids':self.encode(text),'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def num_special_tokens_to_add(self,pair=False):return 4 if pair else 2
    def build_inputs_with_special_tokens(self,a,b=None):return [0]+list(a)+([2,2]+list(b) if b is not None else [])+[2]
    def prepare_for_model(self,ids,**kwargs):
        x=self.build_inputs_with_special_tokens(ids);return {'input_ids':x,'attention_mask':[1]*len(x)}
    def pad(self,rows,padding=True,return_tensors='pt'):
        w=max(len(r['input_ids']) for r in rows)
        return {k:torch.tensor([r[k]+([1] if k=='input_ids' else [0])*(w-len(r[k])) for r in rows]) for k in ['input_ids','attention_mask']}


def factory(cfg,rubric):
    enc=RobertaModel(RobertaConfig(vocab_size=256,hidden_size=768,num_hidden_layers=4,num_attention_heads=12,
                       intermediate_size=32,max_position_embeddings=514,pad_token_id=1,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.),add_pooling_layer=False)
    if cfg['gradient_checkpointing']:enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return m.SingleScoreModel(enc,rubric,cfg)


def must_fail(fn,kind=ValueError):
    try:fn()
    except kind:return
    raise AssertionError('Invalid input/result accepted')


def main():
    nb=json.loads((ROOT/'notebooks/single_trait_latest/AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb').read_text())
    nbformat.validate(nbformat.from_dict(nb))
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    seal=nb['metadata']['aes']['code_sha256']
    canonical='\n\n'.join(c.replace(seal,'__CODE_SHA256__').rstrip() for c in code)
    assert hashlib.sha256(canonical.encode()).hexdigest()==seal==m.CODE_SHA256
    combined='\n\n'.join(code)
    for cell in code:compile(cell,'ST1-native-cell','exec')
    for bad in ["DEVICE =",'files.upload(', 'drive.mount(', 'import tensorflow','import sentencepiece','import google.protobuf','import_protobuf','TRAINING_CODE_SHA256=']:
        assert bad not in combined,bad
    assert (ROOT/'eksperimen/02_tiga_input_single_trait/notebooks/AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb').read_bytes()==(ROOT/'notebooks/single_trait_latest/AES_ST1_Tiga_Input_Subtotal_Rubrik.ipynb').read_bytes()
    assert not any(c.get('outputs') or c.get('execution_count') for c in nb['cells'] if c['cell_type']=='code')
    # Unresolved globals are a common source of notebook Run-all errors.
    tree=symtable.symtable(combined,'ST1','exec');defined=set(tree.get_identifiers())|set(dir(builtins));missing=set()
    def visit(t):
        for s in t.get_symbols():
            if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
        for c in t.get_children():visit(c)
    visit(tree);assert not missing,missing
    # Check exact preservation of inherited E43 sequence/mask/metric implementations.
    original=json.loads((ROOT/'notebooks/experiments/AES_300_E43_E42_S3_MaskedMeanPooling_Native_Learnable_GPU.ipynb').read_text())
    original='\n\n'.join(''.join(c['source']) for c in original['cells'] if c['cell_type']=='code')
    def nodes(s):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    orig,now=nodes(original),nodes((ROOT/'scripts/single_rubric_st1.py').read_text())
    for name in ['ScalarMix','AnswerBiGRUCoAttentionMeanPool','pair_content_windows','context_token_ids','reference_context_positions','gwet_ac2','metrics']:
        assert orig[name]==now[name],name
    print('PASS native notebook, fingerprints, copied E43 architecture, global definitions')
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='st1-check-') as tmp:
        tmp=Path(tmp)
        paths=m.download_inputs(tmp)
        assert all(m.digest(paths[k])==v['sha256'] for k,v in m.INPUTS.items())
        before={k:p.stat().st_mtime_ns for k,p in paths.items()};m.download_inputs(tmp)
        assert before=={k:p.stat().st_mtime_ns for k,p in paths.items()}
        actual=m.read_data(paths['dataset']);split=m.make_split(actual,m.CFG);rubric_records,rubric_text=m.read_rubric(paths['rubric'])
        assert (len(actual.rows),len(split['development']),len(split['test']))==(2688,2148,540)
        assert split['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
        assert len(rubric_records)==14 and actual.y.ndim==1 and actual.y.max()<=10 and actual.y.min()>=4
        print('PASS real GitHub data, rubric, SHA, exact E48 group split and one subtotal target')
        # Independent known numbers: errors1,1,0 => RMSE sqrt(2/3); primary span10.
        expected=np.sqrt(2/3);metric=m.score_metrics([4,6,10],[5,5,10],m.CFG)
        assert abs(metric['RMSE']-expected)<1e-12 and abs(metric['NRMSE_full_rubric']-expected/10)<1e-12
        assert abs(metric['NRMSE_active_scope_4_10']-expected/6)<1e-12
        assert metric['exact_rounded']==1 and m.ordinal_copy([4.5,5.5,-1,12],m.CFG).tolist()==[4,5,0,10]
        assert m.score_metrics([5,5],[5,5],m.CFG)['Pearson'] is None
        # Real tokenizer classes with local BPE assets; converter/TF/Protobuf imports forbidden.
        from tokenizers import ByteLevelBPETokenizer
        from tokenizers.processors import RobertaProcessing
        from unittest.mock import patch
        asset_dir=tmp/'tokenizer-assets';asset_dir.mkdir()
        trainer=ByteLevelBPETokenizer()
        trainer.train_from_iterator(['soal contoh jawaban referensi siswa rubrik '+rubric_text],vocab_size=300,
                                    special_tokens=['<s>','<pad>','</s>','<unk>','<mask>'])
        trainer._tokenizer.post_processor=RobertaProcessing(('</s>',2),('<s>',0))
        trainer.save_model(str(asset_dir));trainer.save(str(asset_dir/'tokenizer.json'))
        (asset_dir/'tokenizer_config.json').write_text(json.dumps({'tokenizer_class':'XLMRobertaTokenizer',
                  'bos_token':'<s>','eos_token':'</s>','sep_token':'</s>','cls_token':'<s>',
                  'unk_token':'<unk>','pad_token':'<pad>','mask_token':'<mask>'}))
        (asset_dir/'config.json').write_text(json.dumps({'model_type':'xlm-roberta'}))
        import transformers.convert_slow_tokenizer as converter
        real_import=builtins.__import__
        def guarded_import(name,*args,**kw):
            if name.startswith(('tensorflow','google.protobuf','sentencepiece')):
                raise AssertionError('Unexpected optional backend/converter import: '+name)
            return real_import(name,*args,**kw)
        localcfg=deepcopy(m.CFG);localcfg['bge']={'checkpoint':str(asset_dir),'revision':'local-fixture'}
        with patch.object(m,'hf_hub_download',return_value=str(asset_dir/'tokenizer.json')), \
             patch.object(converter,'import_protobuf',side_effect=AssertionError('Converter forbidden')), \
             patch('builtins.__import__',side_effect=guarded_import):
            bgetok=m.tokenizer(localcfg,'bge')
            assert bgetok.__class__.__name__=='XLMRobertaTokenizerFast'
            assert bgetok.decode(bgetok.encode('jawaban siswa',add_special_tokens=False)).strip()=='jawaban siswa'
            chunks,info=m.pair_content_windows('jawaban siswa',('soal','referensi'),bgetok,512,128,localcfg)
            assert chunks and info['reference_positions'][0]
        print('PASS actual fast BGE tokenizer class with JSON, TF/Protobuf/SentencePiece imports blocked')
        # Technical fixture: 12 answers, not the research dataset. No pretrained downloads.
        rows=[{'row_id':f'fixture_{i:02d}','student':f's{i}','school':'synthetic','response_number':str(i%2+1),
               'source_row':i+2,'question':'q','reference':'short key','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
        fixture=m.Bundle(rows,np.array([4,5,6,7,8,9,10,4,5,6,7,8],np.float32),np.arange(12),'fixture-only',{'fixture_only':True})
        cfg={**m.CFG,'epochs':2,'effective_batch':4,'patience':1}
        sp=m.make_split(fixture,cfg);tok=Tok()
        checks=m.preflight(fixture,cfg,{'roberta':tok,'bge':tok});assert len(checks)==24
        bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1)
        rv=torch.nn.functional.normalize(torch.randn(1,1024),dim=1)
        # Freeze-cache branch and corruption checks without an actual BGE model.
        class BGE(torch.nn.Module):
            def __init__(self):super().__init__();self.emb=torch.nn.Embedding(256,1024);self.requires_grad_(False)
            def forward(self,input_ids,attention_mask,**kw):
                # Nonconstant contextual CLS stand-in solely for cache mechanics.
                x=self.emb(input_ids);ctx=(x*attention_mask[...,None]).sum(1)/attention_mask.sum(1,keepdim=True)
                return types.SimpleNamespace(last_hidden_state=x+ctx[:,None,:])
        original_encoder=m.encoder;m.encoder=lambda cfg,role:BGE()
        cachevectors,cacherv,coverage=m.prepare_features(fixture,rubric_text,cfg,tmp/'cachetest',tok)
        def no_encoder(*a,**kw):raise AssertionError('Cache reused should not load encoder')
        m.encoder=no_encoder
        cached,rv2,_=m.prepare_features(fixture,rubric_text,cfg,tmp/'cachetest',tok)
        assert torch.equal(cachevectors,cached) and torch.equal(cacherv,rv2)
        cache=next((tmp/'cachetest'/'cache').glob('*.npz'));cache.write_bytes(cache.read_bytes()+b'x')
        must_fail(lambda:m.prepare_features(fixture,rubric_text,cfg,tmp/'cachetest',tok))
        m.encoder=original_encoder
        print('PASS normalization, lower ties, constant metrics, token preflight and BGE cache integrity')
        # Real random RoBERTa architecture, backward, valid/test report, and sealed reuse.
        run=tmp/'fixture-run'
        report=m.run_training(fixture,bge,rv,cfg,tok,sp,run,factory)
        assert m.validate_report(report,fixture,sp,cfg,run)
        assert len(report['folds'])==5 and len(report['test']['predictions'])==len(sp['test'])
        assert all(f['training']['rubric_residual_changed'] for f in report['folds'])
        archive=m.export_results(report,fixture,sp,cfg,rubric_records,checks,run)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and 'model_final_refit.pt' in z.namelist()
            assert {'Hasil_ST1_Single_Trait_Subtotal.xlsx','History_Training_Validasi.svg','report.json','split.json','manifest.json'}<=set(z.namelist())
            manifest=json.loads(z.read('manifest.json'))
            for name,sha in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==sha
        book=load_workbook(run/'hasil/Hasil_ST1_Single_Trait_Subtotal.xlsx',read_only=True,data_only=True)
        for tab in ['Metrik Utama','Jumlah Prediksi Tepat','Prediksi TEST','History CV','History Refit','Rubrik Existing']:
            assert book[tab].max_row>1,tab
        assert book['Prediksi TEST'].max_row==len(sp['test'])+1
        book.close()
        def no_fit(*a,**kw):raise AssertionError('Completed run must not fit or predict again')
        oldfit=m.fit;oldpredict=m.Engine.predict;m.fit=no_fit;m.Engine.predict=no_fit
        cached=m.run_training(fixture,bge,rv,cfg,tok,sp,run,factory)
        assert cached['seal']==report['seal']
        # Simulate interruption after TEST already sealed: regenerate report without any second TEST/train inference.
        (run/'report.json').unlink()
        cached=m.run_training(fixture,bge,rv,cfg,tok,sp,run,factory)
        assert cached['test']==report['test']
        m.fit=oldfit;m.Engine.predict=oldpredict
        bad=deepcopy(report);bad['test']['predictions'][0]['prediction_raw']+=.2
        must_fail(lambda:m.validate_report(bad,fixture,sp,cfg,run))
        bad=deepcopy(report);bad['oof']['predictions'][0]['exact_rounded']=not bad['oof']['predictions'][0]['exact_rounded']
        must_fail(lambda:m.validate_report(bad,fixture,sp,cfg,run))
        bad=deepcopy(report);bad['selection']['test_used_for_selection']=True
        must_fail(lambda:m.validate_report(bad,fixture,sp,cfg,run))
        print('PASS 5CV + refit + TEST fixture, real backward through rubric path, checkpoint, ZIP, readback, corruption rejection and reuse')
        # Every native notebook cell in Run-all order. Only heavy model/data factories replaced by explicit fixtures.
        ns={'__name__':'st1_notebook_test'};seen_training=False;download_calls=[]
        original_cwd=Path.cwd();os.chdir(tmp)
        fake_google=types.ModuleType('google');fake_colab=types.ModuleType('google.colab')
        fake_colab.files=types.SimpleNamespace(download=lambda p:download_calls.append(p))
        saved_modules={k:sys.modules.get(k) for k in ['google','google.colab']}
        sys.modules['google']=fake_google;sys.modules['google.colab']=fake_colab
        try:
            for cell in nb['cells']:
                if cell['cell_type']!='code':continue
                source=''.join(cell['source'])
                if source.startswith('bundle=read_data('):ns['read_data']=lambda path:fixture
                if source.startswith('split=make_split('):
                    # The fixed production split gate is independently verified above against real data.
                    source=source.replace("if split['split_sha256']!='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
                if source.startswith('tokens={role:'):
                    ns['tokenizer']=lambda cfg,role:Tok()
                if source.startswith('bge,rubric_vector,'):
                    ns['prepare_features']=lambda *a,**kw:(bge,rv,checks)
                if source.startswith('RUN_DIR='):
                    ns['CFG']={**cfg};ns['make_model']=factory;seen_training=True
                exec(compile(source,'ST1 cell','exec'),ns)
            assert seen_training and Path(ns['archive']).is_file() and download_calls==[str(ns['archive'])]
        finally:
            os.chdir(original_cwd)
            for k,old in saved_modules.items():
                if old is None:sys.modules.pop(k,None)
                else:sys.modules[k]=old
        print('PASS every notebook cell order through ZIP and simulated Colab auto-download (fixture only)')
    print('ALL ST1 CHECKS PASSED; no research pretrained training performed.')
if __name__=='__main__':main()
