"""Build isolated research-B candidate; never modifies any E-numbered notebook."""
import ast,hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAME='AES_Research_B_S3_E48_Trait_GAT_Org_Lang.ipynb'
MARKER='__RESEARCH_B_GRAPH_CODE_SHA256__'
INTRO='''# Research B · S3 E48 + residual graph attention dua lapis

**Kandidat eksperimen, belum ada hasil QWK.** Dibuat pada folder/branch terpisah agar tidak bertabrakan dengan E60/chat lain. Tidak memakai nomor E61 secara otomatis.

**Hipotesis:** transformasi pesan antar empat representasi trait dapat memperbaiki representasi Organisasi/Kebahasaan. Satu tambahan berupa GAT dua lapis, head4 pada lapis pertama dan head1 pada lapis akhir, width64; dua readout64→64 dimulai nol dan hanya ditambahkan pada hidden kedua trait sasaran. Semua parameter/RNG/prediksi awal E48 sama. Graph tidak membaca skor guru dan tidak memakai LLM/pseudo-label.

**Bukti langsung dan batas:** [Graph-Based Multi-Trait Essay Scoring, EMNLP2025](https://aclanthology.org/2025.emnlp-main.1691/) dan [kode penulis](https://github.com/samlee946/GAT-AES/tree/95d052f7c92d6a0c4a006a693e2e51ebcaee6f80). Metadata/abstrak resmi, README, GNN.py, train_GNN.py dan preprocessing dibaca. Full PDF tidak dapat diakses pada lingkungan riset, sehingga angka pertrait paper tidak ditebak; kuartil prosiding belum diverifikasi. Ini adaptasi lokal residual di E48, **bukan replikasi** model penulis (yang juga memakai feature/embedding nodes dan BERT-large). Source author mendukung dua lapis, empat head pada argumen default; width64 dan dropoutgraph0 adalah pilihan lokal agar ringan dan RNG baseline terjaga. Tidak perlu torch_geometric.

E48 sudah memiliki satu attention antartrait. Graph ini menambah dua transformasi pesan terlatih; pada graph fully-connected empat node, hop kedua **tidak membuka akses ke trait yang sebelumnya tidak terhubung**. Efektivitas komposisi tambahannya harus diuji; kompleksitas baru bukan bukti peningkatan. E59 rubric-level contrast tidak ditumpuk, E60 exemplar tidak dipakai.

**Protokol:** satu S3 + satu treatment,5CV +1refit +1TEST. Semua input penelitian otomatis GitHub terpin; perangkat otomatis, pengguna cukup memilih GPU di menu Colab. Dataset2688aktif/split/label/rubrik/LR/EMA/weightedMSE/subtotal0,50/seed/patience5 tetap E48. Checkpoint minimum pooledNRMSE5 ACTIVE tetap agar tidak mengganti dua faktor sekaligus. PooledOOF dan CVmean±SD dilaporkan terpisah. Holdout lama sudah eksploratif. Sasaran QWK Org/Lang≥0,50 dan macro4≥0,60 bukan jaminan.

Tidak ada forward encoder tambahan per jawaban; graph bekerja pada4×64 hidden yang sudah ada, +16.768 parameter. Grafik/norma/entropy hanya diagnostik; bukan bukti kausal penjelasan nilai.

**Output privat:** Excel04/05, history, OOF/TEST, empat metrik utama, normalisasi fullrubrik4/2/2/2 dan aktif terpisah, hitungan benar/salah/empattraitepat, grafik, split/seal, bobotEMA/BGEcache/OOFraw. File>30MB otomatis dibagi menjadi ZIP valid ≤30MB; unggah semua bagian bernomor. Jangan unggah hasil siswa/bobot ke GitHub publik. Fit terputus diulang; completedfold/refit/TEST direuse dengan checksum. Tidak menjalankan training saat notebook dibangun.
'''
TITLES=['Dependensi','Import dan identitas','Satu resep E48 + graph residual','Input GitHub terpin',
'Dataset dan rubrik existing','Split dan konfigurasi','Window dan mask','Encoder dan tokenizer','Cache BGE frozen',
'Embedding rubrik E48','ScalarMix E48','Head dan concat E48','GAT dua lapis pada empat trait','EMA dan optimizer',
'Empat metrik dan normalisasi','Objective E48 tetap','Training dan diagnostik graph','Cache fit lengkap',
'Lima fold satu resep','Kunci epoch refit','Satu refit dan TEST','Laporan dan CV mean SD','Excel dan ZIP privat','Unduh semua bagian ≤30 MB']

def main():
    parent=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E59_S3_E48_Rubric_Level_Contrast_Org_Lang.ipynb').read_text())
    support=(HERE/'runtime_support.py').read_text()
    defs={n.name:ast.get_source_segment(support,n) for n in ast.parse(support).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    roles={c['metadata'].get('aes_multitrait_role'):''.join(c['source']) for c in parent['cells'] if c['cell_type']=='code'}
    replace_roles={
      'normalized_metrics':['report_metric','metric_table','bgraph_quality'],
      'training_batch':['bgraph_training_batch'], 'training_loop':['train_joint'], 'fit_cache':['fit_contract','cached_fit'],
      'cv_function':['run_bgraph_cv'], 'selection_lock_helpers':['lock_bgraph','verify_bgraph_seal'],
      'final_test_helper':['final_bgraph_test'], 'evaluation_tables':['enriched_predictions','recall_confusion','cv_metric_summary_bgraph','bgraph_report'],
      'zip_helper':['style_bgraph_workbook','package_bgraph_results'], 'audit_bge_helper':['persist_bge_for_audit']}
    cells=[{'cell_type':'markdown','metadata':{},'source':INTRO.splitlines(True)}]
    def code(role,s):
      ast.parse(s);cells.append({'cell_type':'code','metadata':{'aes_multitrait_role':role},'source':s.rstrip().splitlines(True),'outputs':[],'execution_count':None})
    for cell in parent['cells'][1:]:
      if cell['cell_type']=='markdown':
        text=''.join(cell['source'])
        m=re.search(r'## (\d+) ·',text)
        if m:
          i=int(m.group(1));text=f'<a id="proses-{i:02d}"></a>\n## {i:02d} · {TITLES[i-1]}\n'
        elif 'Peta proses' in text:text='### Peta proses\n\n'+'\n'.join(f'- [{i:02d} · {t}](#proses-{i:02d})' for i,t in enumerate(TITLES,1))
        else:text='Weighted MSE empat trait + subtotal0,50; graph hanya mengubah representasi kedua target. Tidak ada loss baru.\n'
        cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)});continue
      role=cell['metadata']['aes_multitrait_role']
      if role in ('level_descriptor_reader','level_embedding_helper'):continue
      if role in replace_roles:s='\n\n'.join(defs[n] for n in replace_roles[role])
      elif role=='level_model':role='graph_model';s=(HERE/'graph_model.py').read_text()
      elif role=='download_helper':s=(HERE/'upload_parts.py').read_text()
      else:s=roles[role].replace('e59','bgraph').replace('E59','RESEARCH_B').replace(parent['metadata']['aes_standalone']['code_sha256'],MARKER)
      if role=='read_inputs':s=s.split('level_records,level_hash=')[0]
      if role=='rubric_features':s=s.split('level_vectors=')[0]
      if role=='e59_settings':
        role='research_b_settings'
        s="""ROOT_RUNS=Path('/content/AES/Research_B_GAT') if Path('/content').exists() else Path.cwd()/'AES_Research_B_GAT'
INPUT_DIR=ROOT_RUNS/'inputs';INPUT_DIR.mkdir(parents=True,exist_ok=True)
DATASET_PATH=''
RUBRIC_PATH=''
RESEARCH_B_CRITERION='minimum pooled NRMSE5 ACTIVE ranges; unchanged E48 checkpoint rule'
graph_records=[{'parameter':k,'value':v} for k,v in {'layers':2,'heads':[4,1],'width':64,'dropout':0.0,'self_loops':True,'targets':'organisasi,kebahasaan','paper_replication':False}.items()]
graph_hash=hashlib.sha256(json.dumps(graph_records,sort_keys=True).encode()).hexdigest()
"""
      if role=='prepare':
        s=s.replace("'candidate':'RESEARCH_B_S3_Rubric_Level_Contrast'","'candidate':'RESEARCH_B_S3_Trait_GAT'")
        s=s.replace("'level_descriptor_records':level_records,'level_descriptor_sha256':level_hash,","'graph_recipe_records':graph_records,'graph_recipe_sha256':graph_hash,")
        s=s.replace("'level_contrast_targets'","'graph_targets'").replace('rubric level2-minus-level1','two-layer trait GAT residual')
      if role=='ema_and_optimizer':s=s.replace(", 'head.level_residuals.'",'')
      if role=='base_settings':s=s.replace('reset_bgraph_s3_level_contrast','research_b_s3_trait_gat')
      if role=='automatic_download':s="upload_paths=split_bgraph_upload(result_zip)\ndownload_bgraph_result(upload_paths)\n"
      code(role,s)
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):c['id']=f'orglang-b-gat-{i:03d}';c['source']=[s.replace(MARKER,fingerprint) for s in c['source']]
    nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},'colab':{'name':NAME},
      'aes_standalone':{'experiment':'RESEARCH_B_S3_Trait_GAT','code_sha256':fingerprint,'recipes_count':1,'new_trainable_parameters':16768,'parent':'E48_00_control','device':'auto','paper_exact_replication':False,'trained_research_results':False}}}
    (HERE/NAME).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    print(NAME,len(cells),'cells',fingerprint)
    return nb
if __name__=='__main__':main()
