"""Build standalone, no-training E48 tokenizer coverage audit for Colab without manual device selection."""
from pathlib import Path
import ast,hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
SOURCE_COMMIT='c09ccd3d0b588d9bece6ac0d664b231618bff4bd'
SOURCE_PATH='notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
FUNCTIONS=['clean','context_token_ids','reference_context_positions','pair_content_windows','prompt_answer_masks']

def original_functions():
    notebook=json.loads(subprocess.check_output(['git','show',SOURCE_COMMIT+':'+SOURCE_PATH],cwd=ROOT,text=True))
    found={}
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        s=''.join(cell['source'])
        try:tree=ast.parse(s)
        except SyntaxError:continue
        for n in tree.body:
            if isinstance(n,ast.FunctionDef) and n.name in FUNCTIONS:found[n.name]=ast.get_source_segment(s,n)
    assert set(found)==set(FUNCTIONS)
    return '\n\n'.join(found[name] for name in FUNCTIONS)+'\n'

def build():
    original=original_functions();runtime=(ROOT/'scripts/audit_e48_token_coverage.py').read_text()
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s):
        if not s.startswith('!'):compile(s,'audit','exec')
        cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'outputs':[],'execution_count':None})
    md('''# Audit E48 · input, token, window dan pooling

Tidak training, tidak CV/refit, tidak memuat bobot encoder, tidak mengubah dataset/rubrik.
Boleh menggunakan runtime GPU Colab. Tidak ada variabel pilihan CPU/GPU atau inisialisasi device manual.
Tokenisasi berjalan di CPU; GPU tidak diperlukan oleh audit token ini. Dataset otomatis GitHub terpin dan tokenizer revisi asli E48.
Audit merekonstruksi input dari kode asli; bukan pembacaan memori/cache run GPU historis.

Yang dibuktikan: berapa token soal/kunci dibuang, token jawaban yang tercakup,
mask soal/jawaban, panjang setiap window, pengulangan akibat overlap, dan bobot
rata-rata CLS antar-window. Hasil tidak membuktikan kualitas semantik fitur
terlatih atau sebab QWK rendah. Jangan membesarkan context/window sebelum
membaca hasil; ini audit resep E48 yang benar-benar digunakan.

ZIP hasil berisi teks konteks dan baris sumber, bersifat privat. Jangan unggah ke repo publik.
''')
    md('## 1 · Dependensi tokenizer, bukan model encoder')
    md('Jika versi lama sudah dijalankan: jalankan setup ini, pilih Runtime → Restart session, lalu Run all. Versi modul yang sudah dimuat tidak otomatis berubah setelah pip. Audit tidak membutuhkan TensorFlow/JAX.')
    code('''import os, sys, subprocess
# Set BEFORE importing Transformers: the audit uses PyTorch mask tensors only.
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ['USE_TORCH'] = '1'
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'transformers==4.48.3', 'sentencepiece>=0.2,<0.3',
    'protobuf>=6.31.1,<7', 'openpyxl>=3.1,<4'])
from google.protobuf import runtime_version
try:
    runtime_version.ValidateProtobufRuntimeVersion(
        runtime_version.Domain.PUBLIC, 6, 31, 1, '', 'audit_dependency_check')
except runtime_version.VersionError as error:
    raise RuntimeError('Protobuf lama masih di memori. Pilih Runtime > Restart session, lalu Run all.') from error
if 'transformers' in sys.modules:
    from transformers.utils import is_tf_available
    if is_tf_available():
        raise RuntimeError('Transformers lama masih mengaktifkan TensorFlow. Restart session, lalu Run all.')
# Exercise the converter path now rather than failing after thousands of answers.
from transformers.convert_slow_tokenizer import import_protobuf
sentencepiece_proto = import_protobuf('E48 audit preflight')
probe = sentencepiece_proto.ModelProto()
probe.ParseFromString(probe.SerializeToString())
print('Setup sesuai; Protobuf/converter lolos dan backend TensorFlow/Flax dinonaktifkan.')
''')
    code('''from pathlib import Path
from urllib.request import urlopen
import unicodedata, hashlib, json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from google.colab import files
''')
    md('## 2 · Fungsi input/window asli E48\nDisalin byte source fungsi, tanpa mengganti kapasitas atau algoritma. Source commit '+SOURCE_COMMIT+'.')
    code(original)
    md('## 3 · Pemeriksaan independen cakupan token\nTidak mempercayai field answer_tokens_uncovered yang ditulis fungsi asal: hitung ulang posisi token dan cocokkan ID setiap window.')
    code(runtime)
    md('## 4 · Unduh dataset sumber yang sama\nWorkbook asli tetap utuh. Audit memakai 2688 jawaban yang dipertahankan E48; dua jawaban nol tidak dikoreksi atau dimasukkan kembali.')
    code('''OUTPUT = Path('/content/Audit_E48_Input_Window')
OUTPUT.mkdir(parents=True, exist_ok=True)
DATASET = OUTPUT/'Dataset_AES_4Sekolah.xlsx'
url='https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
raw=urlopen(url,timeout=90).read()
if hashlib.sha256(raw).hexdigest()!=DATASET_SHA:
    raise ValueError('Checksum dataset berubah; audit dihentikan.')
DATASET.write_bytes(raw)
print('Dataset sumber cocok checksum.')
''')
    md('## 5 · Tokenizer asli kedua encoder\nHanya file tokenizer diunduh. RoBERTa slow seperti E48; fast tokenizer dipakai fungsi asli untuk memeriksa offset referensi. BGE fast seperti E48.')
    code('''tokenizers={}
for role,spec in ROLE_SPECS.items():
    tokenizers[role]=AutoTokenizer.from_pretrained(spec['checkpoint'],revision=spec['revision'],use_fast=spec['fast'])
    print(role,type(tokenizers[role]).__name__,spec['revision'])
''')
    md('## 6 · Audit penuh tanpa forward encoder\nPanjang dihitung sebagai token aktual, bukan perkiraan jumlah kata. Jika pemeriksaan konsistensi gagal, audit berhenti dan tidak menulis status selesai.')
    code('''summary,result_zip=audit_dataset(DATASET,tokenizers,OUTPUT)
display(summary)
''')
    md('''## 7 · Membaca bukti

- `answers_question_cut`: jawaban yang menerima soal terpotong.
- `answers_reference_cut`: jawaban yang menerima kunci terpotong.
- Konteks unik dihitung terpisah agar satu soal yang diulang ratusan kali tidak disangka ratusan masalah berbeda.
- `total_uncovered_answer_tokens` wajib nol. Overlap berarti token diulang, bukan hilang.
- Sheet Konteks per Soal menunjukkan bagian dipertahankan/dibuang; potongan BPE dapat terdecode kurang rapi pada batas.
- Sheet Per Window menunjukkan interval token dan bobot CLS setara 1/jumlahwindow. Ini bukan bobot pengaruh kausal tiap token pada skor.
- Status CHECKED_WITH_REAL_TOKENIZERS hanya muncul setelah pemeriksaan penuh berhasil.
- Feature quality belum diperiksa: perlu checkpoint fold/representasi asli. Audit ini tidak menyatakan CLS/projection/concat sudah terbukti menangkap kualitas tulisan.
''')
    md('## 8 · Unduh laporan privat\nEkspor ulang cukup jalankan cell ini; tidak mengulang training karena notebook ini sama sekali tidak melakukan training.')
    code("print('Hasil privat:',result_zip)\nfiles.download(str(result_zip))\n")
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):c['id']=f'e48-audit-{i:02d}'
    n={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'name':'Audit_E48_Input_Token_Window.ipynb'},'aes_audit':{'kind':'tokenizer_coverage_no_training','source_commit':SOURCE_COMMIT,'source_path':SOURCE_PATH,'original_functions_sha256':hashlib.sha256(original.encode()).hexdigest(),'code_sha256':fingerprint}}}
    out=ROOT/'notebooks/audits/Audit_E48_Input_Token_Window.ipynb';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n')
    # Preserve the previously shared download URL with identical updated content.
    (out.parent/'Audit_E48_Input_Token_Window_CPU.ipynb').write_bytes(out.read_bytes())
    print(out.relative_to(ROOT),fingerprint)
if __name__=='__main__':build()
