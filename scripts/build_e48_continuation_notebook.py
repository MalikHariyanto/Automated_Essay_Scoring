"""Build the next E48 audit checkpoint: archived evidence, no model/training."""
import ast
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAME='Audit_E48_Lanjutan_GitHub.ipynb'
MARKER='__E48_CONTINUATION_SHA256__'


def build():
    source=(ROOT/'scripts/audit_e48_continuation.py').read_text()
    tree=ast.parse(source)
    prelude='\n'.join(ast.get_source_segment(source,n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign)))+'\n'
    defs={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(role,s):
        compile(s,role,'exec');cells.append({'cell_type':'code','metadata':{'aes_audit_role':role},'source':(s.rstrip()+'\n').splitlines(keepends=True),'outputs':[],'execution_count':None})
    def functions(role,names):code(role,'\n\n'.join(defs[n] for n in names))
    def section(n,title,text):md(f'<a id="audit-{n:02}"></a>\n## {n:02} · {title}\n\n{text}\n')
    md('''# Checkpoint kode audit E48 lanjutan · GitHub otomatis

**Lanjutan audit yang sudah dilakukan, bukan E59 atau training ulang.**
Audit token sebelumnya selesai: 2688jawaban, tidak ada soal/kunci terpotong atau token
jawaban hilang pada kedua tokenizer. Notebook ini tidak mengulang tokenisasi itu.

Dengan sumber GitHub yang tersedia, audit berikut memeriksa **konsistensi data/rubrik,
konfigurasi dan jalur source E48, history training, gap OOF–TEST dan perilaku skor dari
rekap hasil asli E48**. Empat metrik utama tetap RMSE, Pearson, QWK dan GwetAC2.
Metrik tersebut merupakan arsip, bukan hasil model baru atau hitung ulang pasangan
prediksi individual. Semua sumber immutable dipin dan diverifikasi checksum.

**Batas kelanjutan:** bobot refit/cache yang belum tersedia tidak bisa dibuat dari
E48.json/Excel. Bagian aktivasi/kontribusi encoder terlatih tetap **PENDING**, tidak
menggunakan pretrained/random model pengganti. Notebook ini menghasilkan laporan
untuk bukti yang tersedia tanpa menjadikan ketiadaan bobot sebagai traceback.
Inventory GitHub gagal karena jaringan dibedakan dari bobot tidak ditemukan.

Tidak mengimpor Torch/Transformers, TensorFlow, SentencePiece atau Protobuf;
tidak mengunduh model/HuggingFace, gitclone, mountDrive, upload/manualpath atau
memilih CPU/GPU. Runtime GPU boleh dipakai; audit ini tidak melakukan forward model.
Dependensi tambahannya hanya openpyxl bila belum terpasang.

Setiap tahap mencatat checkpoint status. Unduhan valid direuse berdasarkan SHA256;
analisis arsip yang ringan dapat diverifikasi ulang tanpa training. Semua laporan
berada dalam satu ZIP dan diunduh otomatis. Jika sumber utama gagal diunduh/validasi,
ZIP berisi status **BLOCKED**, bukan laporan sukses palsu. Error kode takterduga juga
dicatat sebagai kegagalan, bukan dilewatkan diam-diam.

Rubrik, label, split, model dan hasil lama tetap utuh. Tidak menyimpulkan sebab
rendahnya QWK atau kualitas fitur terlatih dari angka agregat/source saja.
''')
    md('### Peta audit\n\n'+ '\n'.join(f'- [{i:02} · {t}](#audit-{i:02})' for i,t in enumerate([
        'Dependensi ringan','Identitas dan helper','Checkpoint input GitHub','Data dan rubrik',
        'Arsip hasil dan history','Jalur source model','Ketersediaan bobot','Ringkasan',
        'Susun dan verifikasi ZIP','Unduh otomatis'],1)))
    section(1,'Dependensi ringan','Tidak mengubah Torch/CUDA atau memasang stack model. Instal openpyxl hanya jika belum tersedia.')
    code('setup',"""import importlib.util,subprocess,sys
if importlib.util.find_spec('openpyxl') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','openpyxl>=3.1,<4'])
import openpyxl
print('openpyxl:',openpyxl.__version__,'| tidak memuat model/Transformers')
""")
    section(2,'Identitas dan helper','Dataset/rubrik/source/ringkasan E48 dipin. Semua definisi dieksekusi langsung di notebook, bukan worker remote.')
    code('imports_constants',prelude+f"\nAUDIT_CODE_SHA256='{MARKER}'\n")
    functions('io_helpers',['sha256','canonical','dump','fetch_checked','workbook_records'])
    section(3,'Checkpoint input GitHub','Cache lokal runtime otomatis; tidak ada isian path. Jika sumber rusak/gagal, tahap berikut dilewati dan laporan status tetap dibuat.')
    functions('controller',['ContinuationAudit'])
    code('load_inputs',"""ROOT_RUN=Path('/content/Audit_E48_Lanjutan') if Path('/content').exists() else Path.cwd()/'Audit_E48_Lanjutan'
audit=ContinuationAudit(ROOT_RUN/AUDIT_CODE_SHA256[:12],AUDIT_CODE_SHA256)
audit.step('INPUT_GITHUB',audit.load_inputs)
""")
    section(4,'Data dan rubrik sumber','Verifikasi2690→2688,269siswa, dua0pending, subtotal dan rentangrubrik. Tidak mengubah skor atau mengulang audit token.')
    functions('data_helpers',['audit_data'])
    code('run_data',"audit.step('DATA_RUBRIC',audit.data)\n")
    section(5,'Arsip metrik dan history E48','Fokus kontrol terpilih. Empat metrik utama, normalisasi aktif/penuh, history/checkpointCV dan hitungan error biner dicek konsistensinya. Ini arsip OOF/TEST historis, bukan evaluasi model baru.')
    functions('results_helpers',['audit_results'])
    code('run_results',"audit.step('ARCHIVED_E48_RESULTS',audit.results)\n")
    section(6,'Jalur source asli','Membaca AST tanpa menjalankan training. Karakterisasi input→encoder→concat→rubrik→head tidak sama dengan pengukuran kualitas/kontribusi fitur trained.')
    functions('source_helpers',['audit_source'])
    code('run_source',"audit.step('STATIC_SOURCE',audit.source)\n")
    section(7,'Ketersediaan bobot GitHub','Hanya metadata dua branch, tanpa gitclone/bobot/cache download. Tidak ditemukan→PENDING; gagalakses→UNVERIFIED; ditemukan→belum divalidasi sebagai run trained. Semua kondisi tetap memungkinkan laporan bukti yang tersedia.')
    functions('inventory_helpers',['inspect_github_artifacts'])
    code('run_inventory',"audit.step('TRAINED_ARTIFACT_INVENTORY',audit.inventory)\n")
    section(8,'Baca ringkasan','Pisahkan tahap arsip yang selesai dan tahap trained yang belum dijalankan. Angka ini tidak memilih treatment E59.')
    code('show_summary',"""print(json.dumps(audit.facts,ensure_ascii=False,indent=2))
if 'Metrik Utama Arsip' in audit.tables:
    for row in audit.tables['Metrik Utama Arsip']:
        print(row['stage'],row['trait'],'| RMSEraw=',round(row['RMSE_raw'],6),
              'Pearson=',round(row['Pearson'],6),'QWK=',round(row['QWK'],6),'AC2=',round(row['Gwet_AC2'],6))
""")
    section(9,'Susun dan verifikasi satu ZIP','Excel dibaca ulang, CRC dan hash anggota diperiksa. Laporan gagal tetap berstatusBLOCKED; tidak mengklaim audit aktivasi selesai.')
    code('package_results',"result_zip=audit.finalize()\n")
    section(10,'Unduh otomatis','Jika browser menahan unduhan, ulang hanya cell ini. Tidak ada training atau forward model yang perlu diulang.')
    functions('download_helper',['download_audit_zip'])
    code('automatic_download',"download_audit_zip(result_zip)\n")
    fingerprint=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):
        c['source']=[line.replace(MARKER,fingerprint) for line in c['source']];c['id']=f'e48-cont-{i:03}'
    nb={'nbformat':4,'nbformat_minor':5,'cells':cells,'metadata':{
        'colab':{'name':NAME,'provenance':[]},'kernelspec':{'display_name':'Python3','language':'python','name':'python3'},
        'aes_audit':{'name':'E48_GITHUB_CONTINUATION','code_sha256':fingerprint,'source_E48_commit':'c09ccd3d0b588d9bece6ac0d664b231618bff4bd',
          'new_training':False,'new_inference':False,'scope':'archived results/data/static source; trained stage pending',
          'parent_audit_commit':'0f4c7c256d85a9b215402d997989d203f8b089eb'}}}
    target=ROOT/'notebooks/audits'/NAME;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    print(json.dumps({'notebook':str(target),'code_sha256':fingerprint,'sections':10,'cells':len(cells)}))
    return nb


if __name__=='__main__':build()
