"""ST5 technical verification: synthetic encoders, actual source hashes, no research training."""
import os,sys,json,hashlib,tempfile,types,subprocess,zipfile,io
from pathlib import Path
from copy import deepcopy
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/st5-check-hf')
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parent))
import single_rubric_st5 as m
import single_rubric_st4 as parent
from check_st3_refit import TinyEncoder
from check_st1_single_rubric import Tok,must_fail
ROOT=Path(__file__).resolve().parents[1]
NAME='AES_ST5_S3_CORN_Ordinal_GPU.ipynb'
def factory(cfg,rubric):return m.SingleScoreModel(TinyEncoder(),rubric,cfg)

def run():
 torch.set_num_threads(2)
 nb=json.loads((ROOT/'notebooks/single_trait_latest'/NAME).read_text());nbformat.validate(nbformat.from_dict(nb))
 code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];fingerprint=nb['metadata']['aes']['code_sha256']
 assert hashlib.sha256('\n\n'.join(c.replace(fingerprint,'__CODE_SHA256__').rstrip() for c in code).encode()).hexdigest()==fingerprint==m.CODE_SHA256
 assert (ROOT/'eksperimen/02_tiga_input_single_trait/notebooks'/NAME).read_bytes()==(ROOT/'notebooks/single_trait_latest'/NAME).read_bytes()
 assert all(not c['outputs'] and c['execution_count'] is None for c in nb['cells'] if c['cell_type']=='code')
 for c in code:compile(c,'ST5 native','exec')
 cfg=m.CFG;y=torch.tensor([0.,4.,9.,10.]);z=torch.randn(4,10,requires_grad=True)
 # Independent per-task conditional subset formula, including omitted high thresholds.
 terms=[];den=0
 for k in range(10):
  use=y>k-1;v=z[use,k];target=(y[use]>k).float()
  terms.append(-(torch.nn.functional.logsigmoid(v)*target+torch.nn.functional.logsigmoid(-v)*(1-target)).sum());den+=int(use.sum())
 ref=sum(terms)/den;actual=m.corn_loss(z,y,cfg)
 assert torch.allclose(ref,actual,atol=1e-7)
 grad=torch.autograd.grad(actual,z,retain_graph=True)[0];assert torch.allclose(grad,torch.autograd.grad(ref,z,retain_graph=True)[0],atol=1e-7)
 accumulated=sum(m.corn_loss_parts(z[i:i+1],y[i:i+1],cfg)[0]/den for i in range(4))
 assert torch.allclose(actual,accumulated,atol=1e-7) and torch.allclose(grad,torch.autograd.grad(accumulated,z)[0],atol=1e-7)
 assert torch.count_nonzero(grad[0,1:])==0
 extreme=torch.tensor([[1000.,-1000.]*5],requires_grad=True);m.corn_loss(extreme,[5],cfg).backward();assert torch.isfinite(extreme.grad).all()
 assert torch.allclose(m.corn_tails(torch.zeros(1,10)),torch.tensor([[.5**k for k in range(1,11)]]))
 tails=m.corn_tails(torch.randn(100,10));assert torch.all(torch.diff(tails,dim=1)<=0)
 assert m.score_metrics([0,10],[10,0],cfg)['QWK']==-1
 print('PASS CORN conditional math/gradients/effective batch denominator/monotonic decoder/signed metrics')
 with tempfile.TemporaryDirectory(prefix='st5-check-') as folder:
  tmp=Path(folder);paths=m.download_inputs(tmp/'inputs');actual=m.read_data(paths['dataset']);real_split=m.make_split(actual,cfg);records,text=m.read_rubric(paths['rubric'])
  assert len(actual.rows)==2688 and real_split['split_sha256']==m.HISTORICAL_S3_ST2['split_sha256']
  cfg={**cfg,'epochs':2,'effective_batch':4,'patience':1,'show_progress':False}
  rows=[{'row_id':f'fixture_{i:02d}','student':f's{i}','school':'SYNTHETIC','response_number':str(i%2+1),'source_row':i+2,'question':'short question','reference':'short reference key','text':f'answer {i}','raw_text':f'answer {i}'} for i in range(12)]
  excluded=[{'row_id':'fixture_pending','source_row':14,'question_no':'1','question':'q','reference':'r','answer':'pending','teacher_subtotal':0.,'reason':'fixture_pending'}]
  bundle=m.Bundle(rows,np.array([4,5,6,7,8,9,10,4,5,6,7,8],np.float32),np.arange(12),'synthetic-fixture-only',{'before':13,'retained':12,'students':12,'excluded':excluded,'fixture_only':True})
  split=m.make_split(bundle,cfg);tok=Tok();torch.manual_seed(42);bge=torch.nn.functional.normalize(torch.randn(12,1024),dim=1);rubric=torch.nn.functional.normalize(torch.randn(1,1024),dim=1)
  torch.manual_seed(71);a=parent.SingleScoreModel(TinyEncoder(),rubric,{**cfg,'coral_classes':11});rng_a=torch.get_rng_state()
  torch.manual_seed(71);b=factory(cfg,rubric);assert torch.equal(rng_a,torch.get_rng_state())
  assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items() if not k.startswith('head.3.'))
  assert sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters())==2304
  features=torch.randn(3,256);m.corn_loss(b.head[3](features),[0,5,10],cfg).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in b.head[3].parameters())
  del a,b;m.release();print('PASS real input hashes/split, unchanged feature weights/RNG, +2304 head parameters and gradients')
  root=tmp/'fixture-run';report=m.run_training(bundle,bge,rubric,cfg,tok,split,root,factory)
  assert len(report['folds'])==5 and report['refit']['training']['schedule_horizon_epochs']==report['selection']['refit_epochs']
  def forbidden(*a,**kw):raise AssertionError('No extra training/TEST')
  fit=m.fit;m.fit=forbidden;assert m.run_training(bundle,bge,rubric,cfg,tok,split,root,forbidden)==report
  (root/'report.json').unlink();predict=m.Engine.predict;m.Engine.predict=forbidden;assert m.run_training(bundle,bge,rubric,cfg,tok,split,root,factory)==report;m.Engine.predict=predict;m.fit=fit
  archive=m.export_results(report,bundle,split,cfg,records,[],bge,rubric,root)
  book=load_workbook(root/'04_Prediksi_dan_Evaluasi.xlsx',data_only=True);assert 'Prediksi Per Tahap' in book.sheetnames and book['Prediksi Semua Essay'].max_row==14;book.close()
  book=load_workbook(root/'05_Riwayat_Pelatihan.xlsx',data_only=True);assert {'CV Mean SD','History CV','History Refit','Learning Rate'}<=set(book.sheetnames);book.close()
  original=torch.load(root/'model_final_refit.pt',weights_only=True);original['state_dict']['fixture_large']=torch.arange(16_000_000,dtype=torch.float32);original['state_dict']['fixture_scalar']=torch.tensor(2);original['state_dict']['fixture_empty']=torch.empty(0)
  torch.save(original,root/'model_final_refit.pt')
  outputs=m.package_st5_results(archive);assert all(p.stat().st_size<=30_000_000 for p in outputs)
  portable=outputs[0].parent
  with zipfile.ZipFile(portable/'ST5_Weights_Index.zip') as z:z.extractall(portable)
  subprocess.run([sys.executable,str(portable/'reconstruct_st5.py')],check=True)
  reconstructed=torch.load(portable/'model_final_refit.pt',weights_only=True)
  assert original.keys()==reconstructed.keys() and all(torch.equal(v,reconstructed['state_dict'][k]) for k,v in original['state_dict'].items())
  assert reconstructed['seal']==original['seal'];print('PASS lifecycle/cache, two workbooks, standalone reports and exact tensor reconstruction incl64MB/scalar/empty')
  # Execute every published native cell with synthetic encoders; no research GPU training.
  ns={'__name__':'st5_fixture'};downloads=[];fake=types.ModuleType('google.colab');fake.files=types.SimpleNamespace(download=lambda p:downloads.append(p));saved=sys.modules.get('google.colab');sys.modules['google.colab']=fake
  native=tmp/'native';native.mkdir();cwd=Path.cwd();os.chdir(native)
  try:
   captured=[]
   for i,cell in enumerate(code):
    if cell.startswith('ROOT=(Path'):
     reference=deepcopy(m.HISTORICAL_S3_ST2);reference['split_sha256']=split['split_sha256']
     ns.update(CFG=cfg,HISTORICAL_S3_ST2=reference,download_inputs=lambda root:paths,read_data=lambda path:bundle,tokenizer=lambda cfg,role:Tok())
     ns['encoder']=lambda cfg,role:TinyEncoder(1024,True) if role=='bge' else TinyEncoder()
    if cell.strip()=='download_st5_result(upload_paths)':ns['display']=lambda v:captured.append(v)
    exec(compile(cell,f'ST5 published cell{i}','exec'),ns)
   assert len(downloads)==1 and 'ST5_Report_' in downloads[0]
   captured[0].children[1].click();assert len(downloads)==2
   ns['fit']=forbidden
   pred=ns['predict_new_answer']('new question','key','answer',cfg,ns['RUN_DIR'],ns['tokens'],text);assert 0<=pred['prediction_raw']<=10
  finally:
   os.chdir(cwd)
   if saved is None:sys.modules.pop('google.colab',None)
   else:sys.modules['google.colab']=saved
 print('ALL ST5 TECHNICAL CHECKS PASSED; synthetic encoders, not research results')

if __name__=='__main__':run()
