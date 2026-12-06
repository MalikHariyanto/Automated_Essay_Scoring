"""Build the native S3-only continuation. Never changes historical ST2 files."""
import ast
import hashlib
import json
import re
from pathlib import Path
from build_st1_single_rubric_notebook import SETUP

ROOT = Path(__file__).resolve().parents[1]
NAME = 'AES_ST3_S3_Lanjut_Refit_Horizon25_Tanpa_CV_Ulang.ipynb'
INTRO = '''# ST3 · S3 saja · Lanjut refit dari keputusan CV ST2

**Tidak menjalankan S1, S2, atau lima CV lagi.** S1/S2 hanya baseline historis yang sudah disimpan terpisah di GitHub. Target tetap **satu Skor_Total guru per jawaban, 0–10**, jumlah empat aspek; bukan total per siswa atau empat keluaran trait.

**Satu perubahan:** refit tetap **7 epoch**, tetapi scheduler mempertahankan horizon maksimum **25 epoch** seperti CV. RoBERTa fine-tuned, BGE frozen, proyeksi256, concat1024, ScalarMix, BiGRU/co-attention, rubrik, MLP, MSE, seed, LR awal, dropout dan batch ST2 tetap. Ini studi protokol, bukan CORAL atau fusion baru. Peningkatan hasil belum terbukti.

Keputusan CV lama sudah diaudit: best epoch **7,12,4,10,6 → ceil median7**. Bukti agregat dan hash report lama dibawa sebagai provenance, sehingga tidak perlu file input CV manual. Tidak menyertakan teks, ID atau prediksi individual mahasiswa dalam notebook publik. **CV Mean SD dan Pooled OOF Lama adalah hasil ST2, bukan OOF baru ST3.**

Dataset/rubrik otomatis dari GitHub terpin commit8f1fd236 dan SHA256. Sebanyak2690 jawaban sumber→2688 aktif,269siswa,2148development/540TEST, split siswa/duplikat sama ST2. Dua nol pending ditampilkan tanpa prediksi; tidak diubah menjadi nilai lain. Model/tokenizer Hugging Face dikunci revisi. Perangkat otomatis tanpa prompt atau cell inisiasiCPU/GPU; gunakan GPU pada menu Colab bila tersedia. Runtime baru boleh digunakan; encoding BGE perlu diulang jika cache belum ada.

**Resep tetap:** encoderLR5e−6, komponen lain1e−4, AdamW/weight decay0,01/warmup ratio0,10/clip1, batch8/micro1, dropout0,1. Refit memakai seed142 seperti ST2, tidak memakai validation/early stopping baru. Warmup step dihitung dari horizon25; training berhenti setelah7epoch. Bobot final bukan EMA. Estimasi training refit dari T4 lama~33menit, di luar encoding/setup/evaluasi; bukan jaminan waktu.

**Metrik:** RMSE/MAE raw pada skala0–10; NRMSE/NMAE penuh dibagi10, diagnostic aktif dibagi6. Pearson/QWK/GwetAC2 tidak dibagi rentang. Tepat kategori memakai clip/nearest integer/tie0,5ke bawah. Toleransi ±0,7 hanya ukuran operasional tambahan, bukan standar paper atau exact correctness. TEST tidak digunakan memilih epoch/horizon. Holdout lama telah dibaca, sehingga evaluasi berikutnya tetap eksploratif.

**Semua essay:** satu model refit memprediksi development sebagai TRAIN_REFIT_IN_SAMPLE dan TEST secara terpisah. Development ini **bukan OOF baru** dan tidak boleh dipakai sebagai klaim generalisasi. Empat metrik/count tiap tahap dipisahkan; tidak dihitung sebagai satu campuran.

**Run all dari atas.** Kode native per proses, tanpa worker tersembunyi, Drive atau upload input wajib. Output privat mencakup Excel berformat, history, prediksi, sumber/kontrak/split, bukti CV lama, baseline agregat S1/S2 dan bobot refit. ZIP lebih dari30MB dipecah menjadi ZIP bernomor maksimal30MB: **simpan dan unggah SEMUA bagiannya**. Jangan unggah hasil privat ke GitHub publik. Cell unduh aman diulang tanpa training/TEST ulang. Fit terputus harus dimulai ulang; refit/TEST yang sudah selesai dapat dipakai ulang jika hash cocok. Prediksi jawaban baru pada bagian terakhir bersifat opsional.
'''

NOTES = {
    '01': 'Konfigurasi training tetap ST2. Parameter bukan keputusan baru dari TEST. Kode ini hanya mendefinisikan S3.',
    '02': 'Dataset dan rubrik otomatis GitHub; cache input hanya diterima bila SHA256 cocok.',
    '03': 'Token, window, mask, ScalarMix, BiGRU/co-attention dan metrik sama jalur S3 ST2.',
    '04': 'Skor_Total diverifikasi sebagai jumlah skor guru, lalu dipakai sebagai satu y. Skor guru bukan fitur forward.',
    '05': 'Split siswa dan duplikat direkonstruksi untuk membuktikan partisi yang sama. Tidak melatih fold CV.',
    '06': 'Audit token/mask sebelum encoding berat. Fast BGE tokenizer JSON menghindari converter Protobuf/SentencePiece.',
    '07': 'BGE frozen membaca tiga teks/rubrik sekali lalu disimpan sebagai cache. Bukan melatih S2.',
    '08': 'Hanya model dan Engine S3. Urutan inisialisasi parameter dan matematika forward dipertahankan dari ST2.',
    '09': 'RMSE raw, normalisasi, tepat kategori dan toleransi dipisahkan. Prediksi raw tidak diperbaiki diam-diam.',
    '10': 'Fit refit7epoch memakai total scheduler steps berdasarkan25epoch. Tidak melakukan early stopping atau melihat TEST.',
    '11': 'Snapshot hanya agregat CV ST2 dan baseline S1/S2. Bukan memanggil training lama atau memuat data siswa publik.',
    '12': 'Gate memeriksa resep, median epoch, sumber, split, bobot dan seluruh metrik/count dari prediksi tersimpan.',
    '13': 'Satu refit S3→bobot tersimpan→satu TEST. Completed report/prediction dapat dipakai ulang dengan kontrak/hash.',
    '14': 'Excel memisahkan TEST, TRAIN in-sample, CV/OOF historis, dan baseline historis S1/S2. Salah kategori dibold merah.',
    '15': 'Prediksi baru tanpa skor guru memakai bobot refit final. Tidak menghitung akurasi atau menjalankan TEST lagi.',
    '16': 'ZIP besar dipartisi merata. Setiap bagian punya SHA256 dan script penggabung; semua bagian diperlukan.',
}


def build():
    path = ROOT/'scripts/single_rubric_st3.py'
    src = re.sub(r"CODE_SHA256 = '[a-f0-9]{64}'", "CODE_SHA256 = '__CODE_SHA256__'", path.read_text())
    cells = []
    def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):
        ast.parse(s)
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.rstrip().splitlines(True)})
    md(INTRO)
    md('## Setup pustaka\n\nPertahankan Torch/CUDA bawaan runtime. Backend TensorFlow/Flax dinonaktifkan sebelum Transformers dimuat.')
    code(SETUP.replace('/tmp/st1_core_constraints.txt','/tmp/st3_core_constraints.txt'))
    # Initial docstring is explanatory; every executable import/global lives in section01.
    for chunk in re.split(r'^# %% ',src,flags=re.M)[1:]:
        title,body=chunk.split('\n',1);number=title[:2]
        md('## '+title+'\n\n'+NOTES[number])
        lines=body.splitlines(True);buffer=[]
        for node in ast.parse(body).body:
            start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',[])])-1
            segment=''.join(lines[start:node.end_lineno])
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                if buffer:code('\n'.join(buffer));buffer=[]
                md('### `'+node.name+'`\n\nDefinisi untuk tahap ini; menjalankan cell definisi belum menjalankan training.')
                code(segment)
            else:buffer.append(segment)
        if buffer:code('\n'.join(buffer))
    md('## 17 · Input otomatis dan pemeriksaan data')
    code("""ROOT=(Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True,exist_ok=True)
paths=download_inputs(ROOT)
bundle=read_data(paths['dataset'])
rubric_records,rubric_text=read_rubric(paths['rubric'])
scenario_cfg={**CFG,'scenario':'S3'}
split=make_split(bundle,scenario_cfg)
refit_epochs=validate_reference(PRIOR_CV,scenario_cfg,bundle,split)
print('DATA:',len(bundle.rows),'jawaban aktif | development:',len(split['development']),'| TEST:',len(split['test']))
print('CV lama dipakai sebagai bukti: tidak melatih fold/S1/S2. Refit:',refit_epochs,'epoch; scheduler:',scenario_cfg['epochs'])
display(pd.DataFrame(cv_metric_summary({'cfg':PRIOR_CV['cfg'],'folds':PRIOR_CV['folds']})))
""")
    md('## 18 · Audit token dan cache fitur BGE frozen\n\nBelum menjalankan training RoBERTa. Skor guru tidak digunakan menghasilkan fitur BGE.')
    code("""tokens={role:tokenizer(scenario_cfg,role) for role in ['roberta','bge']}
coverage_preflight=preflight(bundle,scenario_cfg,tokens)
dump(ROOT/'preflight_coverage.json',coverage_preflight)
bge,rubric_bge,bge_coverage=prepare_features(bundle,rubric_text,scenario_cfg,ROOT,tokens['bge'])
print('BGE frozen/cache:',tuple(bge.shape),'rubrik:',tuple(rubric_bge.shape))
RUN_DIR=ROOT/('S3_'+identity(st3_contract(bundle,bge,rubric_bge,scenario_cfg,split,PRIOR_CV))[:16])
""")
    md('## 19 · Jalankan S3: refit7epoch→TEST\n\nSatu refit, tanpa CV ulang. Loss/RMSE online, optimizer updates, AMP skips dan LR per kelompok dicetak. TEST baru dibaca setelah checkpoint refit tersimpan.')
    code("""report=run_refit_only(bundle,bge,rubric_bge,scenario_cfg,tokens['roberta'],split,RUN_DIR)
display(pd.DataFrame([{'stage':stage,**report[key]['metrics']} for stage,key in [('TEST','test'),('TRAIN_REFIT_IN_SAMPLE','train_refit')]]))
""")
    md('## 20 · Simpan hasil lengkap\n\nExcel memuat prediksi2688jawaban dengan tahap nyata, dua nol pending tanpa prediksi, baseline historis S1/S2, serta bukti CV lama. Tidak menghasilkan prediksi OOF baru.')
    code("""archive=export_st3(report,bundle,split,rubric_records,bge_coverage,RUN_DIR,bge,rubric_bge)
upload_paths=split_st3_upload(archive)
print('Output siap:',len(upload_paths),'file unduhan. Simpan SEMUA bagian bernomor.')
""")
    md('## 21 · Unduh / unduh ulang\n\nCell ini tidak memanggil training, refit, atau TEST. Jika browser menahan unduhan banyak file, izinkan multiple downloads atau unduh dari panel Files Colab. Semua bagian wajib disimpan.')
    code('download_st3_result(upload_paths)')
    md('## 22 · Opsional: prediksi satu jawaban baru\n\nBagian ini boleh dibiarkan kosong. Evaluasi sebelumnya sudah selesai; pesan input kosong bukan error. Isi soal dan kunci sebagai konteks, lalu jawaban siswa. Tidak perlu skor guru.')
    code("""NEW_QUESTION=''
NEW_REFERENCE=''
NEW_ANSWER=''
if all(x.strip() for x in [NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER]):
    new_prediction=predict_new_answer(NEW_QUESTION,NEW_REFERENCE,NEW_ANSWER,scenario_cfg,RUN_DIR,tokens,rubric_text)
    display(pd.DataFrame([new_prediction]))
else:
    print('Opsional dilewati: evaluasi dan hasil unduhan sudah selesai. Isi tiga teks lalu jalankan ulang hanya cell ini jika ingin prediksi baru.')
""")
    md('''## Dasar metode dan batas interpretasi

Perubahan scheduler adalah studi protokol proyek: jumlah langkah warmup/decay dipertahankan terhadap horizon maksimum CV, bukan teknologi baru atau hasil optimal yang sudah terbukti. Arsitektur/scoring mengikuti S3 ST2 pada commit0f642cbf. Rujukan fondasi tetap Transformer(Vaswani2017), RoBERTa(Liu2019), ScalarMix/ELMo(Peters2018), BGE-M3(Chen2024), dan AdamW(Loshchilov/Hutter2019). Nilai hyperparameter merupakan resep proyek.

CORAL, BalancedMSE, gate dan weighting baru **tidak diimplementasikan** pada notebook ini. Baseline S1/S2 adalah hasil historis resep berbeda, bukan kontrol ulang untuk mengisolasi encoder. CV/OOF lama tidak berubah karena studi ini hanya refit. Runtime/versi dan hash fitur baru dicatat; bila berbeda dari arsip, jangan menyebut perbandingan bit-identik atau membuktikan sebab tunggal. Holdout historis eksploratif. Training pretrained baru belum dijalankan saat kode diterbitkan; pengujian teknis bukan hasil penelitian.
''')
    canonical='\n\n'.join(''.join(c['source']).rstrip() for c in cells if c['cell_type']=='code')
    fingerprint=hashlib.sha256(canonical.encode()).hexdigest()
    for i,c in enumerate(cells):
        c['id']=f'st3-{i:03d}'
        if c['cell_type']=='code':c['source']=[s.replace('__CODE_SHA256__',fingerprint) for s in c['source']]
    path.write_text(src.replace('__CODE_SHA256__',fingerprint))
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'colab':{'name':NAME},
        'aes':{'experiment':'ST3_S3_Refit_Horizon_25','code_sha256':fingerprint,'new_scenarios':['S3'],
               'historical_baselines':['S1','S2'],'new_cv_fits':0,'refit_epochs':7,'scheduler_horizon_epochs':25}},'nbformat':4,'nbformat_minor':5}
    blob=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    for parent in ['notebooks/single_trait_latest','eksperimen/02_tiga_input_single_trait/notebooks']:
        p=ROOT/parent/NAME;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(blob)
    print('Built',NAME,len(cells),'native cells; code SHA',fingerprint)

if __name__=='__main__':build()
