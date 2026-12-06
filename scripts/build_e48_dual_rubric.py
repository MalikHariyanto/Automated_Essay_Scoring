"""Generate an isolated E48 variant: BGE + current RoBERTa encode the same rubric."""
import ast,hashlib,json,subprocess
from pathlib import Path
import black
ROOT=Path(__file__).resolve().parents[1]
PARENT='4ca6cb11be3886fdeafffc785a8e6367a2855ac8'
NAME='AES_Dual_Rubrik.ipynb'

SAVE_RUBRIC='''def save_dual_rubric_vectors(cfg,rubric,output,folder):
    # Kedua representasi ini berasal dari model final EMA, bukan OOF.
    model=load_final_model(Path(output)/'refit',cfg,rubric).eval()
    with torch.no_grad():
        values=model.roberta(input_ids=model.roberta_rubric_ids,
            attention_mask=model.roberta_rubric_mask,return_dict=True).last_hidden_state[:,0,:].float()
        bge_query=torch.stack([layer(model.rubric_vectors[i]).float() for i,layer in enumerate(model.head.rubric_queries)])
        roberta_query=model.head.roberta_rubric_query(values)
    np.savez_compressed(Path(folder)/'rubric_dual_final.npz',
        bge=model.rubric_vectors.cpu().numpy(),roberta=values.cpu().numpy(),
        bge_query=bge_query.cpu().numpy(),roberta_query=roberta_query.cpu().numpy(),
        combined_query=(bge_query+roberta_query).cpu().numpy())
    dump(Path(folder)/'rubric_dual_final.json',{'scope':'final EMA rubric representations; not OOF, not student features',
        'same_rubric_texts':True,'roberta_trainable':True,'bge_frozen':True,
        'roberta_pooling':'last-layer CLS','query_rule':'BGE query + projected RoBERTa rubric CLS',
        'roberta_rubric_projection_norm':float(model.head.roberta_rubric_query.weight.detach().float().norm()),
        'model_sha256':digest(Path(output)/'refit'/'model_final_refit.pt'),
        'vectors_sha256':digest(Path(folder)/'rubric_dual_final.npz')})
    del model;release()
'''

class Treatment(ast.NodeTransformer):
    def visit_ClassDef(self,node):
        if node.name=='PromptAwareHeads':
            init=next(n for n in node.body if getattr(n,'name','')=='__init__')
            init.body+=ast.parse('''with torch.random.fork_rng(devices=[]):
    self.roberta_rubric_query=nn.Linear(768,64,bias=False)
    nn.init.zeros_(self.roberta_rubric_query.weight)
''').body
            trait=next(n for n in node.body if getattr(n,'name','')=='trait_state')
            trait.args.args.append(ast.arg(arg='roberta_rubric_vector'))
            for n in trait.body:
                if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='query' for x in n.targets) and 'rubric_queries' in ast.unparse(n.value):
                    n.value=ast.parse('(self.rubric_queries[index](rubric_vector)+self.roberta_rubric_query(roberta_rubric_vector)).reshape(1,1,64)',mode='eval').body
        if node.name=='MultiTraitModel':
            forward=next(n for n in node.body if getattr(n,'name','')=='forward')
            index=next(i for i,n in enumerate(forward.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='encoded' for t in n.targets))
            forward.body[index+1:index+1]=ast.parse('''rubric_encoded=self.roberta(input_ids=self.roberta_rubric_ids,
    attention_mask=self.roberta_rubric_mask,return_dict=True)
roberta_rubric_vectors=rubric_encoded.last_hidden_state[:,0,:]
''').body
            for n in ast.walk(forward):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='trait_state':
                    n.args.append(ast.parse('roberta_rubric_vectors[index]',mode='eval').body)
        if node.name=='FusionJoint':
            init=next(n for n in node.body if getattr(n,'name','')=='__init__')
            init.body+=ast.parse('''rubric_texts=[cfg['rubric_texts'][name] for name,_,_,_ in TRAITS]
tok=tokenizer(cfg,'roberta')
tokens=tok(rubric_texts,padding=True,truncation=False,return_tensors='pt')
if tokens['input_ids'].shape[1]>cfg['roberta_max_length']:
    raise ValueError('Rubrik melebihi kapasitas RoBERTa; teks tidak dipotong diam-diam.')
self.register_buffer('roberta_rubric_ids',tokens['input_ids'].detach().clone())
self.register_buffer('roberta_rubric_mask',tokens['attention_mask'].detach().clone())
''').body
        return node

    def visit_FunctionDef(self,node):
        if node.name=='write_workbook':
            # Use the current formatter for prediction and exclusion sheets alike.
            source=ast.parse((ROOT/'scripts/skripsi_e48_sections.py').read_text())
            return next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='write_workbook')
        if node.name=='optimizer_groups':
            for n in ast.walk(node):
                if isinstance(n,ast.Tuple) and any(isinstance(v,ast.Constant) and v.value=='head.rubric_queries.' for v in n.elts):
                    n.elts.append(ast.Constant('head.roberta_rubric_query.'))
        if node.name=='export_report':
            index=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='files' for v in n.targets))
            node.body[index:index]=ast.parse('save_dual_rubric_vectors(cfg,rubric,output,folder)').body
        return node

def transform(source):
    tree=Treatment().visit(ast.parse(source));ast.fix_missing_locations(tree)
    # These changes identify output folders and manifests; baseline/input files remain untouched.
    text=ast.unparse(tree).replace('AES_Final','AES_Dual_Rubrik').replace('AES_Skripsi_Final','AES_Skripsi_Dual_Rubrik')
    text=text.replace('S3 — RoBERTa + BGE-M3 | Resep final E48','S3 — RoBERTa + BGE-M3 | Dua representasi rubrik')
    text=text.replace('E48_FINAL','E48_DUAL_RUBRIC').replace('Kontrol terpilih pada pencarian E48','Varian E48: dua representasi rubrik')
    return black.format_str(text,mode=black.Mode(line_length=100))

def build():
    original=json.loads(subprocess.check_output(['git','show',PARENT+':skripsi_final/notebook/AES_Final.ipynb'],cwd=ROOT))
    previous=original['metadata']['aes_final']['code_sha256']
    cells=[]
    for cell in original['cells']:
        cell=json.loads(json.dumps(cell));source=''.join(cell['source'])
        if cell['cell_type']=='markdown':
            if source.startswith('# Penilaian Esai Otomatis'):
                source='''# S3 — Dua Representasi Rubrik

Varian E48: **teks rubrik guru yang sama** di-encode oleh BGE-M3 frozen (1024dimensi) dan RoBERTa fine-tuned (768dimensi). Keduanya memandu attention terhadap token jawaban. Ini dua representasi, bukan dua rubrik penilaian atau skor guru baru.

S3 saja: lima CV baru → refit → TEST. Dataset/rubrik otomatis dari dua file GitHub yang sama; sumber2690jawaban termasuk2nol tetap utuh, penyaringan aktif2688 dilakukan di kode. Loss, LR, seed, split, scheduler dan empat metrik mengikuti E48 final. Baseline S1/S2 historis.

RoBERTa meng-encode empat rubrik lagi pada setiap forward memakai bobot model saat itu dan menerima gradien. Embedding RoBERTa rubrik tidak dibekukan atau dicache selama training. Tambahan satu proyeksi768→64 (49.152parameter, LRrubrik3e−5) menjumlahkan queryRoBERTa dan queryBGE. Proyeksi baru berawal0 untuk mempertahankan keluaran awal saat eval; setelah update kedua jalur dapat berkontribusi. Pilihan pooling CLS, penjumlahanquery dan inisialisasi0 adalah adaptasi lokal, belum terbukti meningkatkan QWK.

Komputasi/memori bertambah karena ada forwardRoBERTa tambahan. Gunakan runtime GPU baru; jangan mencampur hasil/cachenya dengan E48 final. Representasi rubrik final disimpan pada `rubric_dual_final.npz`, berscope EMAfinal, bukan OOF.
'''
            source=source.replace('File rubrik arsip E48 tetap memuat deskriptor0','File rubrik arsip tetap memuat deskriptor0')
            source=source.replace('Head prompt/rubrik/relasi dan EMA adalah resep E48 lokal; bukan penambahan metode baru pada notebook final.',
                'Komponen prompt/relasi/EMA mengikuti E48. Varian ini menambahkan representasi rubrik RoBERTa dan penjumlahan query sebagai adaptasi lokal yang perlu diuji.')
            if source.startswith('## 6.'):
                source+='\nQuery BGE1024→64 ditambah query rubrik RoBERTa768→64. RoBERTa yang sama membaca input esai dan rubrik; bukan menambah model encoder ketiga.\n'
            cell['source']=source.splitlines(True)
        else:
            source=source.replace(previous,'__CODE_SHA256__')
            name=next((n.name for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))),None)
            if name=='export_report':
                cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                    'source':black.format_str(SAVE_RUBRIC,mode=black.Mode(line_length=100)).splitlines(True)})
            changed=transform(source)
            if 'BASE_CONFIG =' in changed:
                changed+='\nBASE_CONFIG.update(dual_rubric=True,roberta_rubric_pooling="last_layer_CLS",rubric_query_combination="sum",new_parameters=49152)\n'
            # Simple purpose comments remain visible above classes/functions.
            if name:changed='# '+{'PromptAwareHeads':'Gunakan kedua representasi rubrik untuk query attention.',
                'MultiTraitModel':'Encode input esai dan rubrik dengan RoBERTa yang sama.',
                'FusionJoint':'Simpan token rubrik; nilainya di-encode ulang selama training.'}.get(name,'Proses '+name.replace('_',' ')+'.')+'\n'+changed
            cell['source']=changed.rstrip().splitlines(True);cell['execution_count']=None;cell['outputs']=[]
        cells.append(cell)
    canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code')
    fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'dual-rubric-{i:03d}'
        if c['cell_type']=='code':c['source']=[line.replace('__CODE_SHA256__',fingerprint) for line in c['source']]
    original['cells']=cells;original['metadata']['colab']['name']=NAME
    original['metadata']['aes_final'].update(code_sha256=fingerprint,parent=PARENT,variant='dual_rubric_representation',new_parameters=49152)
    (ROOT/'skripsi_final/notebook'/NAME).write_text(json.dumps(original,ensure_ascii=False,indent=1)+'\n')
    source=subprocess.check_output(['git','show',PARENT+':scripts/skripsi_e48_final.py'],cwd=ROOT,text=True).replace(previous,'__CODE_SHA256__')
    runtime=transform(source).replace('__CODE_SHA256__',fingerprint)
    runtime+='\nBASE_CONFIG.update(dual_rubric=True,roberta_rubric_pooling="last_layer_CLS",rubric_query_combination="sum",new_parameters=49152)\n'
    runtime+='\n'+black.format_str(SAVE_RUBRIC,mode=black.Mode(line_length=100))
    (ROOT/'scripts/e48_dual_rubric.py').write_text(runtime)
    print('Built',len(cells),'cells;',sum(c['cell_type']=='code' for c in cells),'code cells;',fingerprint)

if __name__=='__main__':build()
