"""Build standalone E48 refit inference diagnosis. No optimizer/training functions."""
import ast,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REV='c09ccd3d0b588d9bece6ac0d664b231618bff4bd'
PATH='notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
MARKER='__E48_REPRESENTATION_AUDIT_SHA__'
NAMES=['clean','digest','dump','Bundle','contexts_from_bundle','mean_by_essay','context_token_ids','reference_context_positions','pair_content_windows','pair_batch_windows','prompt_answer_masks','device_name','split_rubric_sections','read_rubric_descriptors','rubric_excel_descriptors','ScalarMix','IndependentTraitHeads','PromptAwareHeads','MultiTraitModel','identity','read_joint_data','FusionJoint','JointEngine','fit_contract','gwet_ac2','category_values','one_metric']

def sources():
    n=json.loads(subprocess.check_output(['git','show',REV+':'+PATH],cwd=ROOT,text=True));found={}
    for c in n['cells']:
        if c['cell_type']!='code':continue
        s=''.join(c['source'])
        try:t=ast.parse(s)
        except SyntaxError:continue
        for node in t.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in NAMES:
                start=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
                found[node.name]='\n'.join(s.splitlines()[start:node.end_lineno])
    assert set(found)==set(NAMES)
    return found

def build():
    src=sources();cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s,role):
        compile(s,role,'exec');cells.append({'cell_type':'code','metadata':{'aes_audit_role':role},'source':s.splitlines(keepends=True),'outputs':[],'execution_count':None})
    def defs(names):return '\n\n'.join(src[n] for n in names)+'\n'
    md('''# Audit representasi E48 terlatih · tanpa training/CV ulang

**Kode E48 asli tidak menyimpan bobot setiap fold; hanya prediksi OOF dan bobot refit EMA.**
Audit ini membaca checkpoint refit dan memeriksa mekanisme pada development yang pernah
menjadi data latihnya: **IN-SAMPLE DIAGNOSTIC, bukan OOF/test/generalization**.
Metrik OOF lama ditampilkan dari cache asli secara terpisah, tanpa mengarang fitur OOF.

Satu forward RoBERTa per jawaban development. Kontribusi beberapa jalur dinonaktifkan
melalui rekonstruksi head dari aktivasi kecil; tidak mengulang encoder untuk setiapvarian.
BGE memakai cache frozen asli. Tidak memuat model BGE, tidak menjalankan optimizer,
TEST, refit, sweep, atau membuat E59. Bobot/file E48 tidak diubah.

Diperlukan folder run E48 asli pada Drive: selection_locked.json, split.json,
E48_00_control/refit/model_final_ema.pt + complete.json, cache validation lima fold,
serta E48/shared_cache/cache BGE. **ZIP workbook saja tidak memuat bobot tersebut.**
Jika artefak hilang, notebook berhenti sebelum menghitung model; tidak fallback training.
Output berisi ID/prediksi/aktivasi diagnostik privat; jangan unggah ke GitHub publik.
''')
    md('## 1 · Setup teks tanpa TensorFlow/konversi Protobuf')
    code('''import os,sys,subprocess
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
os.environ['USE_TORCH']='1'
subprocess.check_call([sys.executable,'-m','pip','install','-q',
    'transformers==4.48.3','openpyxl>=3.1,<4','scikit-learn>=1.5,<2'])
import transformers
from transformers.utils import is_tf_available,is_flax_available,import_utils
if transformers.__version__!='4.48.3' or is_tf_available() or is_flax_available():
    raise RuntimeError('Modul lama masih aktif. Runtime > Restart session, lalu Run all.')
# Text-only E48; avoid optional incompatible vision operators.
import_utils._torchvision_available=False
''','setup')
    code('''from pathlib import Path
from urllib.request import urlopen
from dataclasses import dataclass
from collections import Counter,defaultdict
from copy import deepcopy
import gc,hashlib,json,math,warnings,random,platform
import numpy as np
import pandas as pd
import torch
from torch import nn
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModel,AutoConfig,AutoTokenizer
from google.colab import drive,files
TRAITS=(('isi','Skor_Isi',1,4),('organisasi','Skor_Organisasi',1,2),('kebahasaan','Skor_Tata_Bahasa',1,2),('mekanik','Skor_Mekanik',1,2))
OUTPUT_NAMES=['isi','organisasi','kebahasaan','mekanik','subtotal']
JOINT_MIN=np.array([1,1,1,1,4],dtype=np.float32)
JOINT_SPAN=np.array([3,1,1,1,6],dtype=np.float32)
E47_CODE_SHA256='ddf55072f29a203481004c6d176e061a1841ae810f74c82f8137e3176cd5d750'
E48_CODE_SHA256='b5a26666ba7cdb11c190ee832f556e74be3ec06ccb7fe8043b48c6c9c5f66be0'
AUDIT_CODE_SHA256='''+repr(MARKER)+'\n','imports')
    md('## 2 · Fungsi data dan input asli E48')
    code(defs(NAMES[:15]+['identity','read_joint_data','fit_contract']),'source_data')
    md('## 3 · Arsitektur dan scoring asli E48\nDefinisi ini membangun model, tidak melatihnya. Seluruh parameter kemudian diisi dari checkpoint refit dengan strict loading.')
    code(defs(['ScalarMix','IndependentTraitHeads','PromptAwareHeads','MultiTraitModel','FusionJoint','JointEngine','gwet_ac2','category_values','one_metric']),'source_model')
    md('## 4 · Pemeriksaan artefak, perekam aktivasi dan diagnosis sensitivitas')
    code((ROOT/'scripts/audit_e48_trained_paths.py').read_text(),'audit_core')
    md('## 5 · Temukan run asli di Drive\nE48_RUN_DIR boleh kosong untuk pencarian otomatis pada folder normal E48. Tidak ada pilihan CPU/GPU manual.')
    code('''drive.mount('/content/drive')
E48_ROOT=Path('/content/drive/MyDrive/AES/E48')
E48_RUN_DIR=''  # isi hanya jika run disimpan di lokasi lain/ada duplikat
run=find_e48_run(E48_ROOT,E48_RUN_DIR)
original_cfg,split,weights,run_proof=verify_run(run)
print('Run terverifikasi:',run)
print('Checkpoint:',weights)
print('Fold asli menyimpan prediksi, bukan bobot; audit baru = refit development IN-SAMPLE.')
''','find_run')
    md('## 6 · Dataset/rubrik GitHub dan cache BGE asli\nInput identik E48; tidak memperbaiki label, rubrik, atau mengulang encoder BGE. Cache yang hilang dilaporkan, tidak diregenerasi diam-diam.')
    code('''INPUTS=Path('/content/Audit_E48_Representasi/inputs');INPUTS.mkdir(parents=True,exist_ok=True)
public='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/'
def checked_input(name,relative,sha):
    p=INPUTS/name
    if not p.exists() or digest(p)!=sha:
        raw=urlopen(public+relative,timeout=90).read()
        if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Input checksum berbeda: '+name)
        p.write_bytes(raw)
    return p
dataset=checked_input('Dataset_AES_4Sekolah.xlsx','datasets/penelitian/Dataset_AES_4Sekolah.xlsx',DATA_SHA)
rubric=checked_input('Rubrik_AES_Guru_E35.xlsx','eksperimen/03_tiga_input_multi_trait/rubrik/Rubrik_AES_Guru_E35.xlsx',RUBRIC_SHA)
bundle=read_joint_data(dataset,DATA_SHA);verify_bundle(bundle,split)
texts,rubric_hash=read_rubric_descriptors(None,'Rubrik guru unggahan; SHA256:'+digest(rubric),rubric_excel_descriptors(rubric.read_bytes()))
if rubric_hash!=original_cfg['rubric_descriptors_sha256']:raise ValueError('Deskriptor rubrik berbeda.')
bge,bge_sha=load_frozen_bge(bundle,original_cfg,E48_ROOT)
oof_ids,oof_prediction=stored_oof(run,original_cfg,split)
print('Data/split/rubrik/cache BGE dan OOF asli terverifikasi. TEST tidak dijalankan.')
''','inputs')
    md('## 7 · Muat bobot refit; perangkat otomatis\nHanya konfigurasi/tokenizer RoBERTa dari Hugging Face. Bobot scoring/encoder berasal dari file refit Drive, bukan pretrained baru atau model acak untuk hasil audit.')
    code('''cfg={**original_cfg,'device':'auto'}
device=device_name(cfg)
state=torch.load(weights,map_location='cpu',weights_only=True)
if not isinstance(state,dict) or 'rubric_vectors' not in state:raise ValueError('Checkpoint bukan state_dict E48.')
rv=state['rubric_vectors'].detach().clone()
if rv.shape!=(4,1024) or not torch.isfinite(rv).all() or not torch.allclose(rv.norm(dim=1),torch.ones(4),atol=1e-4):raise ValueError('Buffer rubrik tidak sesuai.')
pretrained_cfg=AutoConfig.from_pretrained(cfg['roberta']['checkpoint'],revision=cfg['roberta']['revision'])
if pretrained_cfg.hidden_size!=768:raise ValueError('Arsitektur RoBERTa berbeda.')
roberta=AutoModel.from_config(pretrained_cfg,add_pooling_layer=False)
model=FusionJoint(roberta,cfg,rv)
model.load_state_dict(state,strict=True)
del state,roberta
model.requires_grad_(False).eval().to(device)
tok=AutoTokenizer.from_pretrained(cfg['roberta']['checkpoint'],revision=cfg['roberta']['revision'],use_fast=False)
tok._aes_reference_fast=AutoTokenizer.from_pretrained(cfg['roberta']['checkpoint'],revision=cfg['roberta']['revision'],use_fast=True)
probe=tok.encode('Kalimat uji.',add_special_tokens=False);print('Tokenizer decode:',tok.decode(probe))
engine=JointEngine(model,bundle,bge,cfg,tok)
run_proof.update(dataset_sha256=DATA_SHA,split_sha256=EXPECTED_SPLIT,bge_cache_sha256=bge_sha,audit_code_sha256=AUDIT_CODE_SHA256,
    torch_version=torch.__version__,transformers_version=transformers.__version__,device=device,
    accelerator=torch.cuda.get_device_name() if device=='cuda' else 'CPU')
contract=identity(run_proof)
OUTPUT=E48_ROOT.parent/'Audit_E48_Representasi'/contract[:20]
OUTPUT.mkdir(parents=True,exist_ok=True)
dump(OUTPUT/'contract.json',run_proof)
print('Perangkat:',run_proof['accelerator'],'| audit:',OUTPUT)
''','load_model')
    md('## 8 · Satu forward per jawaban development; checkpoint progres audit\nAktivasi ringkas disimpan per64jawaban. Fit/TEST E48 tidak dijalankan. Rerun audit yang identik mereuse bagian lengkap dengan checksum, bagian terputus diulang.')
    code("features=collect_development(model,engine,split['development'],OUTPUT/'features',contract)\nprint('Aktivasi development lengkap:',len(features['prediction']))\n",'capture')
    md('''## 9 · Rekonstruksi baseline dan intervensi head

Rekonstruksi harus cocok dengan forward asli (selisih raw ≤1e−4 dan kategori identik),
atau analisis dihentikan. Intervensi dipisah: tanpa kontribusi projection BGE,
tanpa fitur CLS RoBERTa, tanpa residual rubrik, tanpa residual prompt, tanpa residual antartrait.
Ini bukan retrained ablation dan dapat menggeser distribusi fitur.

Zero CLS tidak mematikan RoBERTa seluruhnya: jalur token jawaban masih aktif.
Zero projection BGE tidak mematikan embedding rubrik BGE. Subtotal tidak dinilai dalam intervensi.
Norm terbesar bukan bukti jalur paling penting; kenaikan QWK in-sample tidak memilih E59.
''')
    code('''tables,result_zip=diagnostic_report(bundle,split,features,model,oof_ids,oof_prediction,run_proof,OUTPUT)
if digest(weights)!=run_proof['model_sha256']:raise RuntimeError('File bobot sumber berubah selama audit.')
display(tables['Metrik OOF Arsip'])
display(tables['Metrik Refit Diagnostik'])
display(tables['Sensitivitas Jalur'])
display(tables['Norma Aktivasi'])
''','report')
    md('## 10 · Unduh satu ZIP privat\nMetrik OOF arsip dan refit in-sample berada di sheet berbeda. Tidak ada hasil TEST baru, teacher LLM, perubahan label, atau training tambahan.')
    code("print('Hasil privat:',result_zip)\nfiles.download(str(result_zip))\n",'download')
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):c['id']=f'e48-path-audit-{i:02d}';c['source']=[line.replace(MARKER,fingerprint) for line in c['source']]
    n={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'name':'Audit_E48_Representasi_Checkpoint.ipynb'},'aes_audit':{'code_sha256':fingerprint,'source_commit':REV,'scope':'development_refit_in_sample_only','training':False,'test_inference':False}}}
    path=ROOT/'notebooks/audits/Audit_E48_Representasi_Checkpoint.ipynb';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
    print(path.relative_to(ROOT),fingerprint)
if __name__=='__main__':build()
