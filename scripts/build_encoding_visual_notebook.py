"""Build a small Colab notebook that downloads reviewed code from a pinned commit."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def build():
    pin=subprocess.check_output(['git','log','-1','--format=%H','--','scripts/visualisasi_encoding_kode2.py',
                                 'scripts/extract_kode2_embedding_readonly.py'],cwd=ROOT,text=True).strip()
    paths=['scripts/extract_kode2_embedding_readonly.py','scripts/visualisasi_encoding_kode2.py']
    hashes={}
    for path in paths:
        raw=(ROOT/path).read_bytes()
        if raw!=subprocess.check_output(['git','show',pin+':'+path],cwd=ROOT):
            raise ValueError('Commit modul source dahulu sebelum membangun notebook.')
        hashes[path]=hashlib.sha256(raw).hexdigest()
    cells=[]
    def add(kind,source):
        source=textwrap.dedent(source).strip()+'\n'
        cell=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True),id=f'encoding-{len(cells):02d}')
        if kind=='code':
            ast.parse(source);cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','''
        # Contoh encoding S1, S2, S3 — angka dan visualisasi

        Kode, dataset, dan rubrik diunduh otomatis dari GitHub dengan versi dan checksum tetap.
        Notebook ini memuat **checkpoint refit EMA yang sudah selesai**, lalu menjalankan inferensi
        untuk 10 jawaban siswa demo pertama. **Tidak menjalankan training, CV atau refit.**

        Output satu ZIP berisi Excel, sembilan gambar PNG/SVG, seluruh vektor NPZ, dan metadata.
        Gambar utama memakai soal pertama; sepuluh jawaban tersedia pada Excel dan NPZ.
        Vektor token sebelum transformer dibedakan dari encoding kontekstual dan fitur per trait.

        **Sebelum Run all:** pastikan folder hasil lama S1/S2/S3 masih berada di Google Drive.
        Bobot hasil training tidak disimpan di GitHub. Jika bobot hilang, notebook berhenti dan
        tidak menggantinya dengan model acak. T4 disarankan untuk mempercepat forward.

        Contoh berasal dari TEST historis dan hanya digunakan untuk inspeksi representasi.
        Ini bukan evaluasi independen baru. File hasil berisi teks jawaban asli dan disimpan privat.
    ''')
    add('markdown','## 01 · Setup pustaka')
    # Reuse the already reviewed native Colab setup, adding only plotting support.
    old=json.loads((ROOT/'skripsi_final/notebook/Ekstraksi_Embedding_S1_S2_S3_Tanpa_Training.ipynb').read_text())
    setup=''.join(old['cells'][2]['source']).replace('"openpyxl>=3.1,<4"]','"openpyxl>=3.1,<4", "matplotlib>=3.6,<4"]')
    add('code',setup)
    add('markdown','## 02 · Ambil kode otomatis dari GitHub')
    add('code',f'''
        import os, sys, json, hashlib, urllib.request
        from pathlib import Path

        CODE_PIN = {pin!r}
        SOURCE_HASHES = {hashes!r}
        TOOLS = Path('/content/aes_encoding_tools') if 'google.colab' in sys.modules else Path('/tmp/aes_encoding_tools')
        TOOLS.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR', str(TOOLS/'matplotlib_cache'))
        os.environ.setdefault('HF_HOME', str(TOOLS/'huggingface_cache'))
        for relative, expected in SOURCE_HASHES.items():
            url = f'https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/{{CODE_PIN}}/{{relative}}'
            with urllib.request.urlopen(url, timeout=120) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError('Source GitHub tidak cocok: '+relative)
            (TOOLS/Path(relative).name).write_bytes(raw)
        sys.path.insert(0, str(TOOLS))
        import importlib
        import extract_kode2_embedding_readonly as core
        import visualisasi_encoding_kode2 as encoding
        core = importlib.reload(core)
        encoding = importlib.reload(encoding)
        print('Kode GitHub siap; versi source:', CODE_PIN)
    ''')
    add('markdown','''
        ## 03 · Hubungkan Drive dan tentukan folder hasil lama

        Default mengikuti folder output notebook training final. Jika folder dipindahkan,
        ubah RUN_ROOT atau isi SCENARIO_FOLDERS dengan folder skenario masing-masing.
        NOMOR_SISWA=1 memilih siswa demo pertama yang mempunyai soal 1–10 lengkap pada TEST,
        berdasarkan urutan ID, tanpa memilih berdasarkan skor. Tidak perlu mengisi ID siswa asli.
    ''')
    add('code','''
        if 'google.colab' in sys.modules:
            from google.colab import drive
            drive.mount('/content/drive', force_remount=False)

        RUN_ROOT = Path('/content/drive/MyDrive/AES_Empat_Trait_Linear/AES_Kode_2_Residual_LMF_Empat_Head_Linear')
        SCENARIO_FOLDERS = {}
        # Jika dipindah, contoh bentuknya:
        # SCENARIO_FOLDERS = {'S1': '/content/drive/MyDrive/.../S1_...',
        #                     'S2': '/content/drive/MyDrive/.../S2_...',
        #                     'S3': '/content/drive/MyDrive/.../S3_...'}
        NOMOR_SISWA = 1
        OUTPUT = RUN_ROOT/'Contoh_Encoding_Gambar'/f'Siswa_{NOMOR_SISWA:02d}'
        print('Folder hasil lama:', RUN_ROOT)
        print('Folder ekspor:', OUTPUT)
    ''')
    add('markdown','''
        ## 04 · Opsional jika artefak berada di Hugging Face

        Biarkan HF_SOURCES kosong jika memakai Drive. Opsi HF mengunduh file model,
        bukan memanggil Inference Providers. Repo privat memerlukan HF_TOKEN pada Colab Secrets
        (ikon kunci di panel kiri, aktifkan akses notebook).

        Opsi ini memerlukan susunan hasil asli di bawah prefix yang ditentukan:
        reports/configuration.json, reports/split.json, refit/complete.json,
        refit/model_final_refit.pt. Repo aplikasi HF yang hanya memiliki tiga file di folder
        utama belum memenuhi susunan ini. Gunakan Drive untuk output lengkap tersebut.
    ''')
    add('code','''
        HF_SOURCES = {}
        # Contoh susunan lengkap jika tersedia di repo HF:
        # HF_SOURCES = {'S1': {'repo_id': 'akun/repo-model', 'prefix': 'S1_folder'},
        #               'S2': {'repo_id': 'akun/repo-model', 'prefix': 'S2_folder'},
        #               'S3': {'repo_id': 'akun/repo-model', 'prefix': 'S3_folder'}}
    ''')
    add('markdown','''
        ## 05 · Hitung encoding dan ekspor satu ZIP

        Program memeriksa checksum checkpoint, konfigurasi dan split. Setiap skenario dimuat
        sekali untuk sepuluh jawaban. Progress menunjukkan skenario dan nomor soal.
        Semua jawaban diperiksa kesesuaian head dengan/tanpa hook. Jawaban pertama juga
        dibandingkan dengan forward engine asli secara penuh. Prediksi TEST lama dibandingkan
        hanya jika cache dan kontraknya tersedia. Tidak ada klaim parity lama jika cache hilang.
    ''')
    add('code','''
        ARCHIVE = encoding.run_visual_export(
            RUN_ROOT, OUTPUT, scenario_folders=SCENARIO_FOLDERS,
            student_number=NOMOR_SISWA, hf_sources=HF_SOURCES, source_pin=CODE_PIN,
        )
        print('ZIP siap:', ARCHIVE)
    ''')
    add('markdown','## 06 · Lihat contoh gambar')
    add('code','''
        from IPython.display import display, Image
        for name in ['S1_roberta_Encoding_Token.png', 'S2_bge_Encoding_Token.png',
                     'S3_Fitur_Empat_Trait.png', 'S3_Tahap_Fusion.png', 'Alur_Fusion_S3.png']:
            display(Image(filename=str(OUTPUT/'Gambar'/name), width=1000))
    ''')
    add('markdown','## 07 · Download otomatis satu ZIP')
    add('code','''
        if 'google.colab' in sys.modules:
            from google.colab import files
            files.download(str(ARCHIVE))
        else:
            print('Unduh file:', ARCHIVE)
    ''')
    add('markdown','''
        ## Cara membaca hasil

        - **Hasil_Encoding.xlsx** dimulai dengan sheet **Teks dan Embedding**, empat kolom:
          Soal+Kunci+Jawaban Siswa, Embedding S1, Embedding S2, Embedding S3.
          Setiap jawaban mempunyai empat baris sesuai trait, sehingga ada 40 baris data.
          Tiga kolom vektor memuat seluruh 768/1024 komponen fitur head per trait.
          Teks sembilan digit signifikan diperiksa dapat mengembalikan nilai float32 yang identik.
          Sembilan sheet pendukung tetap berisi tokenisasi, preview tahap lain, prediksi dan verifikasi.
        - **Vektor_Lengkap/** memuat 30 NPZ, satu per skenario dan soal. Seluruh komponen
          lookup token, hidden token terakhir, fitur per trait dan tahap fusion tersedia.
          Buka dengan numpy.load(..., allow_pickle=False). Shapes disimpan bersama array.
        - **Gambar/** memuat sembilan diagram/heatmap, masing-masing PNG 300 dpi dan SVG.
          Heatmap token memakai maksimum 20 token window pertama dan 32 komponen.
        - Gambar fusion memperlihatkan komponen dari kedua cabang, termasuk d768–d783
          setelah proyeksi BGE. Residual kecil dapat tampak hampir putih pada skala bersama.
        - Dimensi S1 768, S2 1024, S3 1024. Pada S3, BGE diproyeksikan menjadi 256.
          Empat fitur trait mengikuti ScalarMix/pooling checkpoint masing-masing.
        - Warna merupakan nilai numerik aktual. Komponen yang sama nomornya antar encoder
          tidak menjamin arti yang sama. Bentuk heatmap dan norma besar tidak membuktikan
          akurasi tinggi. Alpha tidak ditafsirkan sebagai persentase kontribusi kausal.
        - Metadata mencatat perangkat, checksum, revisi encoder, dan nilai alpha S3.
          Manifest mencatat checksum berkas output. Bobot tidak dimasukkan ke ZIP.
        - Dataset dan rubrik berasal dari GitHub versi tetap. Rubrik tidak dimasukkan ke encoder.
          Skor guru hanya pembanding. Contoh siswa ini pernah menjadi anggota TEST penelitian.
    ''')
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                                      'language_info':{'name':'python'},'colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':5}
    path=ROOT/'skripsi_final/notebook/Visualisasi_Encoding_S1_S2_S3_Otomatis_GitHub.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    archive=ROOT/'downloads/embedding/Paket_Notebook_Encoding_S1_S2_S3.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    guide=('PANDUAN SINGKAT\n\n'
           '1. Ekstrak ZIP ini.\n'
           '2. Buka colab.research.google.com, pilih File > Upload notebook.\n'
           '3. Pilih Visualisasi_Encoding_S1_S2_S3_Otomatis_GitHub.ipynb.\n'
           '4. Pilih Runtime > Change runtime type > T4 GPU jika tersedia.\n'
           '5. Jalankan Runtime > Run all dan izinkan akses Drive.\n\n'
           'Kode, dataset, dan rubrik otomatis diambil dari GitHub. '
           'Checkpoint final S1/S2/S3 tetap diperlukan di Drive. '
           'Program hanya mengambil encoding tanpa training ulang.\n'
           'Hasil encoding siswa asli baru dibuat setelah notebook dijalankan.\n')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(path,path.name)
        z.writestr('Baca_Dulu.txt',guide)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and z.read(path.name)==path.read_bytes()
    print(path)
    print(archive)
    return path

if __name__=='__main__':build()
