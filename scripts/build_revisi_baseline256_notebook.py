"""Build native, sectioned Colab from reviewed Kode2 plus the agreed baseline revision."""
import ast
import copy
import hashlib
import json
import re
from pathlib import Path
import subprocess
import textwrap
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PARENT_PIN='7287f040fe2fcad48f3d1e5b0e9b757a6822c89d'
PARENT_PATH='skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'
NAME='AES_Revisi_Baseline256_S3_Residual_LMF'


def replace_definition(source,name,replacement):
    nodes=[x for x in ast.parse(source).body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name]
    assert len(nodes)==1,name
    node=nodes[0];lines=source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+replacement.rstrip()+'\n'+''.join(lines[node.end_lineno:])


def build():
    parent=json.loads(subprocess.check_output(['git','show',PARENT_PIN+':'+PARENT_PATH],cwd=ROOT))
    nb=copy.deepcopy(parent)
    additions=(ROOT/'scripts/revisi_baseline256_components.py').read_text()
    definitions={n.name:ast.get_source_segment(additions,n) for n in ast.parse(additions).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    code={i:''.join(c['source']) for i,c in enumerate(nb['cells']) if c['cell_type']=='code'}
    # Setup and folder use a new identity, preserving all previous run folders.
    code[2]=code[2].replace('"openpyxl>=3.1,<4"]','"openpyxl>=3.1,<4", "matplotlib>=3.6,<4"]')
    code[2]=code[2].replace('from collections import Counter','from collections import Counter, defaultdict')
    code[2]=code[2].replace("prepare_run_folder('AES_Kode_2_Residual_LMF_Empat_Head_Linear')",f"prepare_run_folder('{NAME}')")
    code[8]=code[8].replace('print("RoBERTa memakai tokenizer sendiri; BGE memakai tokenizer BGE.")',
                           'print("Tokenizer tiap encoder tetap terpisah; baseline memakai CLS layer terakhir.")')
    code[10]=replace_definition(code[10],'bge_features','''def bge_features(bundle, cfg, output):
    print("BGE frozen: hidden layer terakhir untuk baseline S2; ScalarMix/attention hanya S3.")
    return None''')
    code[12]=replace_definition(code[12],'make_joint_model',definitions['make_joint_model'])
    needle='    def pooled_role(self, indices, role):\n'
    assert code[12].count(needle)==1
    code[12]=code[12].replace(needle,needle+'        if self.cfg["scenario"] in ("S1", "S2"):\n            return baseline_pooled_role(self, indices, role)\n')
    code[12]+='\n\n'+'\n\n'.join(definitions[n] for n in ['Baseline256Model','baseline_pooled_role','architecture_audit','parameter_report'])+'\n'
    code[12]=replace_definition(code[12],'history_report_row',definitions['history_report_row'])
    training=code[14]
    training=training.replace('"inference_weights": "ema"','"inference_weights": cfg["inference_weights"]')
    training=training.replace('payload["inference_weights"] != "ema"','payload["inference_weights"] != cfg["inference_weights"]')
    training=training.replace('Checkpoint bukan model final notebook ini.','Checkpoint bukan model final revisi ini atau jenis bobot berbeda.')
    training=training.replace('    ema = WeightEMA(model, cfg["ema_maximum_decay"], cfg["ema_offset"])\n    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok)',
        '    audit = architecture_audit(model, cfg)\n    parameters = parameter_report(model, cfg).to_dict("records")\n'
        '    ema = WeightEMA(model, cfg["ema_maximum_decay"], cfg["ema_offset"]) if cfg["use_ema"] else None\n'
        '    evaluation = JointEngine(ema.model, bundle, bge, cfg, engine.tok) if ema is not None else engine')
    training=training.replace('                    ema.update(model)','                    if ema is not None:\n                        ema.update(model)')
    training=training.replace('"ema_updates": ema.updates','"ema_updates": ema.updates if ema is not None else 0')
    training=training.replace('ema.model.state_dict()','evaluation.model.state_dict()')
    training=training.replace('ema.model.load_state_dict(best_state)','evaluation.model.load_state_dict(best_state)')
    training=training.replace('float(ema.model.fusion.alpha.detach().cpu()) if hasattr(ema.model, "fusion") else None',
                              'float(evaluation.model.fusion.alpha.detach().cpu()) if hasattr(evaluation.model, "fusion") else None')
    training=training.replace('            "trait_loss": sums[1] / len(training),',
                              '            "trait_loss": sums[1] / len(training),\n            "inference_weights": cfg["inference_weights"],')
    training=training.replace('        "optimizer_counts": counts,',
                              '        "optimizer_counts": counts,\n        "architecture_audit": audit,\n        "parameter_report": parameters,')
    # Reject a supplied config from a different model, even if the code hash matches.
    needle='    model = make_joint_model(cfg, rubric)\n    model.load_state_dict(payload["state_dict"], strict=True)'
    assert needle in training
    training=training.replace(needle,
        '    requested = {k: v for k, v in cfg.items() if k != "stage"}\n'
        '    recorded = {k: v for k, v in payload["cfg"].items() if k != "stage"}\n'
        '    if identity(requested) != identity(recorded):\n        raise ValueError("Konfigurasi loader berbeda dari checkpoint.")\n'+needle)
    assert 'ema.model.state_dict()' not in training
    code[14]=training
    code[16]=code[16].replace('    write_workbook(folder / "05_Riwayat_Pelatihan.xlsx", tables05)',
        '    tables05["Arsitektur Aktual"] = pd.DataFrame([refit["architecture_audit"]])\n'
        '    tables05["Parameter Dilatih"] = pd.DataFrame(refit["parameter_report"])\n'
        '    write_workbook(folder / "05_Riwayat_Pelatihan.xlsx", tables05)')
    code[16]=code[16].replace('Minimum pooled RMSE normalisasi empat trait pada validasi EMA; refit ceil median lima best epoch.',
        'Minimum pooled RMSE normalisasi empat trait; bobot validasi online S1/S2 dan EMA S3. Refit ceil median best epoch CV.')
    code[16]=replace_definition(code[16],'package_all_results',definitions['package_all_results'])
    code[18]=replace_definition(code[18],'configure_scenario',definitions['configure_scenario'])
    code[18]=replace_definition(code[18],'scenario_settings_table',definitions['scenario_settings_table'])
    code[18]+='\nRUNS = {}  # Simpan metadata CV/refit dan prediksi akhir untuk grafik.\n'
    for i,scenario in [(20,'S1'),(22,'S2'),(24,'S3')]:
        code[i]+=f'\nRUNS["{scenario}"] = {{"cfg": cfg_{scenario}, "folder": DIR_{scenario}, "cv": result_{scenario}, "refit": refit_{scenario}, "test": test_{scenario}}}\n'
    # Keep the comparison/export helpers, but postpone all packaging until graphs/encoding exist.
    code[26]=code[26].replace('final_archive = package_all_results(ROOT, RESULTS, comparison)\ndownload_final_result(final_archive)','')
    captions={
        1:'## 01 · Persiapan, versi pustaka dan folder Drive baru\n\nJalankan dari atas. Kode, dataset dan rubrik memakai versi tetap. Semua bobot baru disimpan di folder revisi agar hasil lama tidak tertimpa. Perangkat dipilih otomatis.',
        3:'## 02 · Dataset dan rubrik\n\nTiga teks menjadi input, empat skor guru menjadi target. Seluruh2690baris termasuk nol dipertahankan. Teks rubrik hanya acuan kategori dan laporan.',
        5:'## 03 · Split kelompok, seed42 dan lima fold\n\nS1/S2/S3 memakai indeks yang sama:2130development dan560TEST. Siswa/duplikat terkait tetap satu kelompok. TEST historis telah pernah diamati; revisi ini bersifat eksploratif.',
        7:'## 04 · Tokenisasi dan window per encoder\n\nRoBERTa512/128 dan BGE1024/128. Soal+kunci+jawaban disusun utuh, kemudian dibagi window. Tokenizer mengikuti checkpoint masing-masing.',
        9:'## 05 · Backbone BGE dibekukan\n\nBGE memakai bobot pretrained tetap. S2 melatih proyeksi dan empat head. Pada S3, modul di atas BGE juga belajar.',
        11:'## 06 · Dua baseline256 dan S3 Residual LMF\n\nS1/S2 memakai CLS layer terakhir, mean antarwindow, proyeksi learnable256 dan empat MLP. S3 mempertahankan ScalarMix/prompt attention/intertrait dan Residual LMF1024. Empat keluaran linear tanpa sigmoid. Baca Baseline256Model dan CommonAttentionModel untuk membandingkan jalurnya.',
        13:'## 07 · Training, EMA hanya S3 dan checkpoint per fold\n\nS1/S2 dievaluasi menggunakan bobot online. S3 memakai EMA. Loss MSE empat target normalisasi dan pemilihan epoch memakai RMSE normalisasi validasi. Fit selesai disimpan atomik di Drive. Run all ulang memuat fold selesai; fold terputus diulang.',
        15:'## 08 · Laporan Excel dan pemeriksaan hasil\n\n04berisi prediksi/evaluasi;05berisi riwayat CV/refit, best epoch, durasi, audit arsitektur dan daftar parameter. Label online/EMA dicatat agar pembacaan kurva jelas.',
        17:'## 09 · Konfigurasi efektif dan ringkasan skenario\n\nRoBERTa5e-6, modul baru1e-4, seed42. S1/S2 tidak mempunyai ScalarMix/attention/EMA. S3 tetap lengkap. Perbandingan ini mengevaluasi sistem utuh dan tidak mengisolasi pengaruh dimensi atau fusion saja.',
        19:'## 10 · Jalankan S1 — RoBERTa → proyeksi256 → empat head\n\nLima fold CV → pilih epoch → refit development → prediksi train final dan TEST → dua Excel. Tidak ada EMA.',
        21:'## 11 · Jalankan S2 — BGE frozen → proyeksi256 → empat head\n\nLima fold CV → pilih epoch → refit development → prediksi train final dan TEST → dua Excel. Backbone tetap; proyeksi/head belajar. Tidak ada EMA.',
        23:'## 12 · Jalankan S3 — Residual LMF lengkap\n\nRoBERTa768 + proyeksi BGE256 → fusion1024 → empat MLP hidden256. ScalarMix, prompt/intertrait attention dan EMA tetap aktif. Lima CV → refit → TEST → Excel.',
        25:'## 13 · Ringkasan perbandingan tiga skenario\n\nKumpulkan hasil yang baru dihitung. Belum mengunduh ZIP karena gambar dan encoding dibuat pada bagian berikutnya.',
        27:'## 14 · Prediksi satu jawaban baru, opsional\n\nBiarkan teks kosong bila tidak ingin mencoba input baru. Tidak memakai skor guru sebagai input dan tidak melatih model ulang.',
    }
    nb['cells'][0]['source']=[
        '# Revisi · Baseline256 dan S3 Residual LMF\n\n',
        'S1/S2 adalah baseline sederhana dengan proyeksi learnable256 dan empat head. S3 mempertahankan rancangan lengkap dengan fitur fusion1024.\n\n',
        'Jalankan setiap bagian dari atas atau gunakan Run all. Input otomatis dari GitHub, encoder dari HF, checkpoint langsung di Drive. Output akhir satu ZIP berisi Excel, bobot, encoding dan grafik.\n\n',
        'S3 tidak dijamin unggul. Split, label dan metrik sama untuk ketiga sistem. TEST historis sudah pernah diamati, sehingga revisi ini bukan pengujian independen baru.\n\n',
        'S1/S2 menggunakan bobot online, S3 EMA. Hidden head ketiganya256; fitur sebelum head S1/S2=256, S3=1024. Semua proyeksi dan head belajar melalui optimizer.\n',
        '\n**Urutan belajar**\n\n- Bagian01–09 menyiapkan input, split, fungsi model dan aturan training.\n- Bagian06B memperlihatkan baseline256 dan audit parameter learnable.\n- Bagian10–12 menjalankan lima CV dan refit untuk tiap skenario.\n- Bagian13–17 menghasilkan laporan, gambar, encoding dan satu ZIP.\n- Run all ulang pada kode/pengaturan yang sama memuat fold selesai dari Drive. Fold yang belum selesai diulang.\n',
    ]
    for i,caption in captions.items():nb['cells'][i]['source']=[caption+'\n']
    for i,source in code.items():nb['cells'][i]['source']=source.splitlines(keepends=True)
    # Show the small baseline class in its own native cell for easier study.
    model_source=''.join(nb['cells'][12]['source'])
    before,after=model_source.split('class Baseline256Model',1)
    nb['cells'][12]['source']=before.splitlines(keepends=True)
    nb['cells'][13:13]=[
        {'cell_type':'markdown','metadata':{},'source':['### 06B · Baseline256 dan parameter learnable\n\nProyeksi dan empat head di bawah ini dilatih melalui loss. Baseline tidak mempunyai ScalarMix, prompt/intertrait attention atau alpha. Audit memeriksa modul yang benar-benar dibuat.\n']},
        {'cell_type':'code','metadata':{},'source':('class Baseline256Model'+after).splitlines(keepends=True),'execution_count':None,'outputs':[]},
    ]
    def add(kind,text):
        c={'cell_type':kind,'metadata':{},'source':textwrap.dedent(text).strip().splitlines(keepends=True)}
        if kind=='code':c.update(execution_count=None,outputs=[])
        nb['cells'].append(c)
    add('markdown','''
        ## 15 · Grafik training, validasi, refit dan TEST

        Kurva training/validasi dibuat per fold, dengan penanda best epoch. Refit tidak mempunyai
        validasi. TEST hanya ditampilkan sebagai hasil akhir. Satu gambar confusion matrix berisi
        panel3skenario×4trait, dengan jumlah dan persentase per skor guru. Baris tanpa contoh
        ditandai. PNG300dpi dan SVG disimpan di folder Grafik.
    ''')
    add('code','import matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\n\n'+'\n\n'.join(definitions[k] for k in ['save_plot','draw_training_graphs','draw_test_graphs'])+
        '\n\ndraw_training_graphs(ROOT, RUNS)\nTEST_TABLES = draw_test_graphs(ROOT, bundle, split, RUNS)\nprint("Grafik selesai:", ROOT / "Grafik")\n')
    add('markdown','''
        ## 16 · Encoding lengkap sepuluh jawaban dan contoh visual

        Siswa TEST lengkap pertama menurut urutan ID dipilih tanpa melihat skor. Ini inspeksi
        representasi TEST historis. Sheet utama mempunyai empat kolom: Soal+Kunci+Jawaban,
        EmbeddingS1, EmbeddingS2, EmbeddingS3. Setiap jawaban mempunyai empat baris trait.
        Vektor masukan baseline dibagi bersama sehingga berulang di empat baris. S3 mempunyai
        representasi per trait. Seluruh komponen disimpan, termasuk array token dalam30NPZ.
        Skor guru hanya pembanding. Gambar token memakai preview yang diberi label.
    ''')
    add('code','\n\n'.join(definitions[k] for k in ['encoding_vector_text','encoding_student_indices','encoding_capture',
                       'figure_encoding_example','export_revision_encoding'])+
        '\n\nENCODING_FOLDER = export_revision_encoding(ROOT, bundle, split, RUNS)\nprint("Encoding selesai:", ENCODING_FOLDER)\n')
    add('markdown','''
        ## 17 · Satu ZIP lengkap dan satu download

        Semua skenario, Excel, bobot, grafik dan encoding masuk Hasil_AES_Revisi.zip.
        Tidak ada ZIP per skenario atau ZIP bertumpuk. Salinan tetap di Drive jika unduhan
        browser dibatalkan. File bisa besar karena menyertakan checkpoint lima fold/refit.
        File hasil berisi teks siswa dan disimpan privat. Notebook publik ini tidak berisi hasil.
    ''')
    add('code','final_archive = package_all_results(ROOT, RESULTS, comparison)\ndownload_final_result(final_archive)\n')
    # Source fingerprint changes whenever the actual revision code changes.
    all_source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    old='fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98'
    fingerprint=hashlib.sha256(all_source.replace(old,'CODE_FINGERPRINT').encode()).hexdigest()
    for i,c in enumerate(nb['cells']):
        c['metadata']={};c['id']=f'revisi256-{i:02d}'
        if c['cell_type']=='markdown':
            text=''.join(c['source'])
            text=re.sub(r'(?<=\d)(?=[A-Za-z])',' ',text)
            text=re.sub(r'(RoBERTa|BGE|hidden|rank|trait|Embedding|PNG|SVG|seed|baseline|Baseline|proyeksi|Linear|MLP)(?=\d)',r'\1 ',text)
            c['source']=text.splitlines(keepends=True)
        if c['cell_type']=='code':
            source=''.join(c['source']).replace(old,fingerprint)
            ast.parse(source)
            c['source']=source.splitlines(keepends=True);c['execution_count']=None;c['outputs']=[]
    nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                    'language_info':{'name':'python'},'colab':{'provenance':[]}}
    path=ROOT/'skripsi_final/notebook'/f'{NAME}.ipynb'
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    # Source mirror for code review/testing. It is not imported by Colab.
    source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    (ROOT/'scripts/revisi_baseline256_native.py').write_text(source)
    archive=ROOT/'downloads/embedding/Paket_Notebook_Revisi_Baseline256_S3_LMF.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    guide=('Ekstrak ZIP lalu upload AES_Revisi_Baseline256_S3_Residual_LMF.ipynb ke Colab.\n'
           'Jalankan section01–17 dari atas atau Run all. Input otomatis dari GitHub.\n'
           'Checkpoint dan hasil baru langsung di Drive; hasil lama tidak ditimpa.\n'
           'S1/S2 baseline256 tanpa EMA/ScalarMix/attention; S3 lengkap dengan EMA.\n'
           'Output satu Hasil_AES_Revisi.zip, berisi semua Excel/bobot/grafik/encoding.\n'
           'Training GPU pretrained belum dilakukan saat notebook dipublikasikan.\n')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(path,path.name);z.writestr('Baca_Dulu.txt',guide)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and z.read(path.name)==path.read_bytes()
    print(path);print('Code SHA256',fingerprint);print(archive)
    return path

if __name__=='__main__':build()
