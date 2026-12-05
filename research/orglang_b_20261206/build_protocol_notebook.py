"""Independent schedule-only pilot: original E48 architecture, same CV horizon at refit."""
import ast,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
NAME='AES_Research_B_S3_E48_Schedule_Consistent_Refit.ipynb'
MARKER='__RESEARCH_B_PROTOCOL_SHA256__'
INTRO='''# Research B · audit protokol menjadi pilot: horizon scheduler konsisten

**Prioritas metodologis, bukan teknologi baru atau hasil improvement.** E48CV memakai horizon25epoch, tetapi refit4 memakai horizon4. History asli menunjukkan LRencoder akhirepoch4CV4,666e−6, sedangkan refit0. Code ini mengubah SATU aturan: jumlahstepsscheduler selalu `len(loader) × cfg['epochs']` pada CV maupun refit. Durasi refit tetap ceilmedianbestepochCV; tidak menambah epochatau mengubah label.

**Tidak ada graph, FAMO, CE baru, gate, exemplar atau E59contrast.** Arsitektur/rubrik/loss/seed/LR/EMA tetap E48. Tidak menumpuk perbaikan ini ke notebookgraph. Horizon tetap pernah ada di E17D/E17E pada rezimdata lama; ini uji protokol pada E48sekarang, bukan klaimhipotesis baru. Belum membuktikan penyebab rendahQWK atau improvement.

**Bukti dan sumber:** source E48 commitc09ccd3d dan arsiphistory terverifikasi. [HPO best practices2023](https://doi.org/10.1002/widm.1484) mendukung evaluasi/configuration yang terkontrol, bukan membuktikan bahwa horizon25pasti optimal. SourceSJRmirror2023venueHPOQ1terkonfirmasi, articleScopusrecord tidak diperiksa langsung. Tidak mengutip GAT-AES sebagai dasar model ini.

**SatuS3: 5CV +1refit +1TEST**, satu treatmentprotokol. CV sendiri memiliki horizon yang sama dengan E48. Notebook standalone tetap menghitung CV untuk menghasilkan OOF/history yang lengkap; **tidak otomatis mengambil prediksiCVprivat yang tidak ada diGitHub**. Jika Anda punya cacheCVlain, jangan menyalinnya tanpa verifikasi kontrak. Pertimbangkan biayaCVulang sebelummenjalankan; notebook tidak menjanjikan reusesemua runE48lama. Jangan menjalankan pilotini dangraphmaraton otomatis pada GPUyangsama.

InputGitHubterpin, perangkatotomatis, kode nativeperproses. Original fourtraitoutputs +auxsubtotal; checkpointminimumNRMSE5aktif tetap. Refitdurationdikunci sebelumTEST; holdoutlama eksploratif. Outputprivat lengkap termasukEMAweights/BGEcache/OOF/split, Excel04/05 dan bagianZIP≤30MB. Tidakada hasilpretrainedbaru saatpembuatan. TargetQWKOrg/Lang≥0,50bukanjaminan.
'''

def main():
 nb=json.loads((HERE/'AES_Research_B_S3_E48_Trait_GAT_Org_Lang.ipynb').read_text())
 old=nb['metadata']['aes_standalone']['code_sha256'];cells=[]
 for i,c in enumerate(nb['cells']):
  c=json.loads(json.dumps(c));s=''.join(c['source'])
  if c['cell_type']=='markdown':
   if i==0:s=INTRO
   else:s=s.replace('graph residual','horizon scheduler konsisten').replace('GAT dua lapis pada empat trait','Factory E48 tanpa graph').replace('Training dan diagnostik graph','Training dan diagnostik scheduler').replace('graph hanya mengubah representasi kedua target','hanya horizon scheduler refit yang berubah')
  else:
   role=c['metadata']['aes_multitrait_role'];s=s.replace(old,MARKER).replace('bgraph','bprotocol').replace('RESEARCH_B_S3_Trait_GAT','RESEARCH_B_S3_Schedule_Contract')
   s=s.replace('graph_recipe_records','protocol_recipe_records').replace('graph_recipe_sha256','protocol_recipe_sha256').replace('graph_records','protocol_records').replace('graph_hash','protocol_hash').replace('graph_targets','protocol_targets')
   s=s.replace('/content/AES/Research_B_GAT','/content/AES/Research_B_Schedule').replace('AES_Research_B_GAT','AES_Research_B_Schedule').replace('research_b_s3_trait_gat','research_b_s3_schedule_contract')
   s=s.replace('Hasil_AES_Reset_RESEARCH_B_Trait_GAT_Residual','Hasil_Research_B_E48_Schedule_Consistent').replace('RESEARCH_B_Upload_Part','RESEARCH_B_PROTOCOL_Upload_Part')
   if role=='graph_model':
    role='protocol_factory';s="""def make_joint_model(cfg,rubric_vectors=None):
    if cfg['scenario']!='S3' or cfg['candidate']!='RESEARCH_B_S3_Schedule_Contract':
        raise ValueError('One schedule-only E48 S3 recipe required.')
    return FusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)
"""
   if role=='research_b_settings':
    start=s.index('protocol_records=')
    s=s[:start]+"protocol_records=[{'parameter':'scheduler_horizon_epochs','value':'cfg[epochs] for CV and refit; duration refit unchanged'},{'parameter':'architecture','value':'original E48, no new parameters'}]\nprotocol_hash=hashlib.sha256(json.dumps(protocol_records,sort_keys=True).encode()).hexdigest()\n"
   if role=='training_loop':
    s=s.replace('steps = len(loader) * epochs',"steps = len(loader) * cfg['epochs']")
    begin=s.index("            'graph_scope':");end=s.index('    online_result =',begin)
    s=s[:begin]+"            'scheduler_horizon_epochs':cfg['epochs'],\n            'fit_epochs_requested':epochs,'scheduler_total_steps':steps,\n            'extra_parameters':0}\n\n"+s[end:]
   if role=='training_batch':s=s.replace('**engine.model.head.graph_diagnostics',"**{}")
   if role=='evaluation_tables':
    s=s.replace("tables05['Diagnostik Graph'] = diagnostics[['fold','epoch'] + [c for c in diagnostics if c.startswith('graph_')]]","tables05['Diagnostik Scheduler'] = diagnostics[['fold','epoch','learning_rates_end']]")
    s=s.replace("tables05['Resep Graph']","tables05['Kontrak Scheduler']")
    s=s.replace('RESEARCH_B_E48_S3_Trait_GAT_Residual','RESEARCH_B_E48_S3_Schedule_Contract')
    s=s.replace("'trait_graph_is_local_pilot':True","'schedule_contract_is_local_pilot':True")
    s=s.replace('GAT-AES: two-layer trait graph; local E48 residual adaptation, not the author architecture','E48 source/history scheduler mismatch; same horizon for CV/refit, not a new architecture')
    s=s.replace('https://aclanthology.org/2025.emnlp-main.1691/','https://doi.org/10.1002/widm.1484').replace("'new_trainable_parameters':16768","'new_trainable_parameters':0")
   if role=='prepare':s=s.replace('two-layer trait GAT residual','CV/refit scheduler horizon consistent')
   ast.parse(s);c['metadata']['aes_multitrait_role']=role;c['outputs']=[];c['execution_count']=None
  c['source']=s.splitlines(True);cells.append(c)
 fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
 for i,c in enumerate(cells):c['id']=f'research-b-protocol-{i:03d}';c['source']=[s.replace(MARKER,fp) for s in c['source']]
 nb.update(cells=cells);nb['metadata']['colab']['name']=NAME;nb['metadata']['aes_standalone'].update(experiment='RESEARCH_B_S3_Schedule_Contract',code_sha256=fp,new_trainable_parameters=0,treatment='fixed maximum scheduler horizon for CV/refit; duration unchanged')
 (HERE/NAME).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n');print(NAME,len(cells),fp)
if __name__=='__main__':main()
