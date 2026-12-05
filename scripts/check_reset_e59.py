"""E59 technical checks with synthetic encoders. No pretrained research training."""
import ast,builtins,hashlib,json,os,re,symtable,sys,tempfile,zipfile,io
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace,ModuleType
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e59-test-hf')
import nbformat,numpy as np,torch
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_Reset_E59_S3_E48_Rubric_Level_Contrast_Org_Lang.ipynb'

class TinyEncoder(torch.nn.Module):
    def __init__(self,width=768):
        super().__init__();self.embedding=torch.nn.Embedding(256,width);self.scale=torch.nn.Parameter(torch.ones(width))
        self.dropout=torch.nn.Dropout(.15);self.config=SimpleNamespace(hidden_size=width,num_hidden_layers=4)
    def forward(self,input_ids,attention_mask=None,**kw):
        embedded=self.embedding(input_ids);mask=attention_mask.unsqueeze(-1)
        pooled=(embedded*mask).sum(1)/mask.sum(1)
        hidden=tuple(self.dropout(embedded+(i+1)*.1*pooled[:,None]*self.scale) for i in range(4))
        return SimpleNamespace(last_hidden_state=hidden[-1],hidden_states=(embedded,*hidden))

class Tok:
    padding_side='right'
    def encode(self,text,add_special_tokens=False):
        ids=[4+int(hashlib.sha256(w.encode()).hexdigest()[:4],16)%250 for w in text.split()]
        return self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids
    def __call__(self,text,add_special_tokens=False,return_offsets_mapping=False,**kw):
        if isinstance(text,list):return self.pad([{'input_ids':self.encode(t,True),'attention_mask':[1]*len(self.encode(t,True))} for t in text])
        result={'input_ids':self.encode(text,add_special_tokens)}
        if return_offsets_mapping:result['offset_mapping']=[m.span() for m in re.finditer(r'\S+',text)]
        return result
    def num_special_tokens_to_add(self,pair=False):return 4 if pair else 2
    def build_inputs_with_special_tokens(self,a,b=None):return [0,*a,2] if b is None else [0,*a,2,2,*b,2]
    def pad(self,chunks,padding=True,return_tensors='pt'):
        width=max(len(c['input_ids']) for c in chunks)
        return {k:torch.tensor([c[k]+[1 if k=='input_ids' else 0]*(width-len(c[k])) for c in chunks]) for k in ['input_ids','attention_mask']}

def raises(fn):
    try:fn()
    except (ValueError,RuntimeError,AssertionError):return
    raise AssertionError('Invalid result/cache accepted')

def tiny_encoder(cfg,role):return TinyEncoder(768 if role=='roberta' else 1024).requires_grad_(role=='roberta')

def main():
    nb=json.loads((ROOT/'notebooks/multitrait_reset'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
    assert (ROOT/'notebooks/multitrait_reset'/NAME).read_bytes()==(ROOT/'eksperimen/03_tiga_input_multi_trait/notebooks'/NAME).read_bytes()
    fp=nb['metadata']['aes_standalone']['code_sha256'];roles={}
    for c in nb['cells']:
        if c['cell_type']=='code':
            assert c['outputs']==[] and c['execution_count'] is None
            role=c['metadata']['aes_multitrait_role'];assert role not in roles
            roles[role]=''.join(c['source']);ast.parse(roles[role])
    combined='\n'.join(roles.values())
    assert hashlib.sha256(combined.replace(fp,'__E59_NOTEBOOK_CODE_SHA256__').encode()).hexdigest()==fp
    assert not any(x in combined for x in ['drive.mount','files.upload','LRO_WEIGHT','lro_objective','DEVICE ='])
    assert roles['run_cv'].count('run_e59_cv(')==1 and roles['final_refit_test'].count('final_e59_test(')==1
    symbols=symtable.symtable(combined,'E59','exec');defined=set(symbols.get_identifiers())|set(dir(builtins));missing=set()
    def visit(t):
        for s in t.get_symbols():
            if s.is_referenced() and s.is_global() and s.get_name() not in defined:missing.add(s.get_name())
        for c in t.get_children():visit(c)
    visit(symbols);assert not missing,missing
    skip={'dependency_setup','e59_settings','download_inputs','read_inputs','prepare','frozen_features','rubric_features',
          'run_cv','lock_selection','final_refit_test','build_reports','package_results','automatic_download'}
    ns={'__name__':'e59_check'}
    for role,source in roles.items():
        if role not in skip:exec(compile(source,role,'exec'),ns)
    torch.set_num_threads(2)
    node=next(n for n in ast.parse(roles['prepare']).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='E48_CONTROL_CFG')
    base=ast.literal_eval(node.value)
    control=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
    expected=next(r['config'] for r in control['candidate_configurations'] if r['candidate']=='E48_00_control').copy();expected.pop('optuna_version',None)
    assert base==expected
    print('PASS notebook schema, fingerprint, native globals, one S3, no manual device, exact E48 controls')
    with tempfile.TemporaryDirectory(prefix='e59-check-') as tmp:
        root=Path(tmp);ns['INPUT_DIR']=root/'inputs';ns['INPUT_DIR'].mkdir();ns['DATASET_PATH']=ns['RUBRIC_PATH']=''
        exec(roles['download_inputs'],ns)
        actual=ns['read_joint_data'](ns['dataset_path'],ns['DATASET_SHA256']);actualsplit=ns['make_joint_split'](actual)
        assert actualsplit['split_sha256']=='180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc'
        records,recordhash=ns['read_level_descriptors'](ns['rubric_path'])
        assert [(r['trait'],r['level']) for r in records]==[(a,k) for a in ('organisasi','kebahasaan') for k in (1,2)]
        texts=ns['rubric_excel_descriptors'](ns['rubric_path'].read_bytes())
        _,rubhash=ns['read_rubric_descriptors'](None,'Rubrik guru unggahan; SHA256:'+ns['digest'](ns['rubric_path']),texts)
        assert rubhash==base['rubric_descriptors_sha256']
        ns['encoder']=tiny_encoder;ns['tokenizer']=lambda *a,**kw:Tok()
        cfg=ns['config']({**base,'device':'auto','scenario':'S3','candidate':'E59_S3_Rubric_Level_Contrast',
             'output':str(root/'cache'),'epochs':1,'effective_batch':8,'micro_batch':1,
             'roberta_max_length':64,'bge_max_length':128,'roberta_overlap':4,'bge_overlap':4,
             'context_max_tokens':16,'question_max_tokens':8,'selection_criterion':'minimum pooled NRMSE5 active E48',
             'level_descriptor_records':records,'level_descriptor_sha256':recordhash})
        levels=ns['level_bge_features'](records,cfg,root)
        assert levels.shape==(2,2,1024)
        old_encoder=ns['encoder'];ns['encoder']=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Expected cache reuse'))
        assert torch.equal(levels,ns['level_bge_features'](records,cfg,root));ns['encoder']=old_encoder
        rows=[];labels=[]
        for student in range(7):
            for question in range(1,11):
                rows.append({'row_id':f'fixture-{student}-{question}','student':f's{student}','school':'fixture',
                    'response_number':str(question),'question':f'Pertanyaan tema {question}',
                    'reference':f'Referensi pokok {question}','text':f'Jawaban murid {student} kalimat {question}',
                    'raw_text':f'Jawaban murid {student} kalimat {question}'})
                labels.append([1+(student+question)%4,1+(student+question)%2,1+(student+question//2)%2,1+(student+question//3)%2])
        bundle=ns['Bundle'](rows,np.array(labels,np.float32),np.repeat(np.arange(7),10),'fixture_only',{'excluded_zero_answers':[],'students_retained':7})
        split=ns['make_joint_split'](bundle);cfg['development_indices']=split['development']
        ns['seed_everything'](12);bge=torch.nn.functional.normalize(torch.randn(70,1024),dim=1)
        rubric={'combined':torch.nn.functional.normalize(torch.randn(4,1024),dim=1),'levels':levels}
        ns['seed_everything'](44);original=ns['FusionJoint'](tiny_encoder(cfg,'roberta'),cfg,rubric['combined'])
        rng=torch.random.get_rng_state().clone()
        ns['seed_everything'](44);model=ns['make_joint_model'](cfg,rubric)
        assert torch.equal(rng,torch.random.get_rng_state())
        for name,value in original.state_dict().items():assert torch.equal(value,model.state_dict()[name]),name
        extras=set(dict(model.named_parameters()))-set(dict(original.named_parameters()))
        assert extras=={'head.level_residuals.organisasi.weight','head.level_residuals.kebahasaan.weight'}
        assert sum(dict(model.named_parameters())[n].numel() for n in extras)==98304
        a=ns['JointEngine'](original,bundle,bge,cfg,Tok());e=ns['JointEngine'](model,bundle,bge,cfg,Tok());ids=split['folds'][0]['train'][:3]
        ns['seed_everything'](55);p=a.forward(ids);after=torch.random.get_rng_state().clone()
        ns['seed_everything'](55);q=e.forward(ids)
        assert torch.equal(p,q) and torch.equal(after,torch.random.get_rng_state())
        old_groups=ns['joint_optimizer_groups'](original,cfg);new_groups=ns['joint_optimizer_groups'](model,cfg)
        rate=lambda groups:{id(p):(g['name'],g['lr']) for g in groups for p in g['params']}
        oldmap=rate(old_groups);newmap=rate(new_groups)
        for name,p in original.named_parameters():assert oldmap[id(p)]==newmap[id(dict(model.named_parameters())[name])]
        assert all(newmap[id(dict(model.named_parameters())[n])]==('rubric',cfg['rubric_lr']) for n in extras)
        model.zero_grad(set_to_none=True);pred=e.forward(ids);pred[:,1:3].sum().backward()
        assert all(dict(model.named_parameters())[n].grad.abs().sum()>0 for n in extras)
        # The difference reverses under descriptor swap, after making the residual active.
        model.eval()
        for layer in model.head.level_residuals.values():torch.nn.init.normal_(layer.weight,std=.01)
        captured={}
        hooks=[model.head.level_residuals[t].register_forward_pre_hook(lambda module,args,t=t:captured.__setitem__(t,args[0].detach().clone())) for t in ('organisasi','kebahasaan')]
        with torch.no_grad():
            e.forward(ids);contexts={k:v.clone() for k,v in captured.items()}
            saved=model.head.level_vectors.clone();model.head.level_vectors.copy_(saved.flip(1));e.forward(ids)
            assert all(torch.allclose(captured[t],-contexts[t],atol=1e-6) for t in contexts)
            model.head.level_vectors.copy_(saved)
        for h in hooks:h.remove()
        del original,model,a,e,p,q;ns['release']()
        print('PASS live GitHub data/rubric/split, level cache, exact E48 init/RNG/forward and old LR groups; new gradients and level swap contrast')
        r=ns['report_metric'](np.array([1.,4.]),np.array([1.3,3.7]),1,4)
        assert abs(r['RMSE_raw']-.3)<1e-12 and abs(r['RMSE']-.3)<1e-12 and abs(r['NRMSE']-.075)<1e-12 and abs(r['NRMSE_active']-.1)<1e-12
        output=root/'run';output.mkdir();ns['dump'](output/'split.json',split);ns['persist_bge_for_audit'](bge,bundle,output)
        calls={'fit':0,'test':0};fit=ns['train_joint'];predict=ns['JointEngine'].predict
        def countedfit(*args,**kw):calls['fit']+=1;return fit(*args,**kw)
        def countedpredict(self,indices):
            if list(indices)==split['test']:calls['test']+=1
            return predict(self,indices)
        ns['train_joint']=countedfit;ns['JointEngine'].predict=countedpredict
        result=ns['run_e59_cv'](bundle,split,bge,cfg,rubric,output);seal=ns['lock_e59'](result,split,output)
        values=ns['final_e59_test'](bundle,split,bge,result,rubric,output,seal)
        assert calls=={'fit':6,'test':1},calls
        assert np.array_equal(values,ns['final_e59_test'](bundle,split,bge,result,rubric,output,seal))
        ns['run_e59_cv'](bundle,split,bge,cfg,rubric,output);assert calls=={'fit':6,'test':1}
        tables4,tables5,meta=ns['e59_report'](bundle,split,result,seal,output,values)
        assert len(tables5['CV Mean SD'])==32 and len(tables5['Rubrik Level 1 dan 2'])==4
        assert set(tables4['Prediksi per Jawaban'].stage)=={'OOF','TEST'}
        archive=ns['package_e59_results'](tables4,tables5,meta,result,output)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and any(n.endswith('model_final_ema.pt') for n in z.namelist())
            for name in ['train_online_last.npz','test.npz','test_complete.json','selection_locked.json','split.json','frozen_bge_for_audit.npz','oof_predictions.npz']:
                assert any(n.endswith('/'+name) for n in z.namelist()),name
            book=load_workbook(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('04_Prediksi_dan_Evaluasi.xlsx')))),data_only=True)
            ws=book['Prediksi per Jawaban'];headers={c.value:c.column for c in ws[1]};checked=0
            for row in ws.iter_rows(min_row=2):
                for name in ('isi','organisasi','kebahasaan','mekanik'):
                    if row[headers[name+'_benar_kategori']-1].value is False:
                        assert row[headers[name+'_prediksi']-1].font.bold
                        assert row[headers['jawaban_siswa']-1].font.bold;checked+=1
            assert checked>0
            counts=book['Jumlah Prediksi Benar'];headers={c.value:c.column for c in counts[1]}
            for row in counts.iter_rows(min_row=2):
                assert row[headers['skor_trait_benar']-1].value+row[headers['skor_trait_salah']-1].value==row[headers['jumlah_skor_trait']-1].value
                assert row[headers['persen_skor_trait_salah']-1].number_format=='0.00"%"'
            book.close()
        old=result['prediction'][0,0];result['prediction'][0,0]+=.01
        raises(lambda:ns['verify_e59_seal'](result,split,output,seal));result['prediction'][0,0]=old
        print('PASS 5CV + refit + one TEST, EMA learned contrast, full/active normalization, mean CV/SD, reports/checkpoint ZIP and sealed reuse')
        # Execute all native cells in actual order; replace only models/data with explicit fixtures.
        ns['JointEngine'].predict=predict
        ns2={'__name__':'e59_native_cell_check'};downloads=[];saved_google=sys.modules.get('google.colab')
        fake=ModuleType('google.colab');fake.files=SimpleNamespace(download=lambda p:downloads.append(p));sys.modules['google.colab']=fake
        cwd=Path.cwd();os.chdir(root)
        try:
            for c in nb['cells']:
                if c['cell_type']!='code':continue
                role=c['metadata']['aes_multitrait_role'];source=''.join(c['source'])
                if role=='read_inputs':ns2['read_joint_data']=lambda *a:bundle
                if role=='prepare':
                    source=source.replace("if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':","if False:")
                    source+=f"\nBASE_CFG.update({{k:v for k,v in {cfg!r}.items() if k not in ('output','development_indices')}})\nBASE_CFG['development_indices']=split['development']\n"
                if role=='frozen_features':ns2['bge_features']=lambda *a:bge
                if role=='rubric_features':
                    ns2['rubric_bge_features']=lambda *a:rubric['combined'];ns2['level_bge_features']=lambda *a:rubric['levels']
                exec(compile(source,role,'exec'),ns2)
                if role=='encoder_helpers':ns2['encoder']=tiny_encoder;ns2['tokenizer']=lambda *a,**kw:Tok()
            assert len(downloads)==1 and Path(downloads[0]).is_file()
        finally:
            os.chdir(cwd)
            if saved_google is None:sys.modules.pop('google.colab',None)
            else:sys.modules['google.colab']=saved_google
        print('PASS every notebook cell Run all through 5CV/refit/TEST/Excel/checkpoint ZIP and simulated Colab auto-download')
    print('ALL E59 CHECKS PASSED; synthetic training only, no research performance claimed.')
if __name__=='__main__':main()
