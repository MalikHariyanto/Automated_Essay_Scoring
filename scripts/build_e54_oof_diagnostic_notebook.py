"""Build a self-contained, single-cell diagnostic; no model initialization."""
from pathlib import Path
import hashlib,textwrap
import nbformat
ROOT=Path(__file__).resolve().parents[1]
def build():
    source=(ROOT/'scripts/diagnose_e54_oof_per_question.py').read_text()
    module=source.split("\nif __name__ == '__main__':",1)[0]
    code='def _e54_oof_diagnostic_cell():\n'+textwrap.indent(module,'    ')+'\n    return run_colab()\n\n_e54_oof_diagnostic_cell()\n'
    compile(code,'diagnostic_cell','exec')
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('''# Diagnostik OOF E54 per soal

**Jalankan di Colab terpisah. E56 yang masih training tetap di notebook asal.**

Satu cell ini mencari ZIP hasil E54 pada Drive `MyDrive/AES/E54/runs/`.
Jika beberapa run tidak dapat dibedakan atau file tidak ditemukan, pemilih
upload meminta satu ZIP E54. Dataset acuan diunduh otomatis dari commit GitHub yang dipin dan diperiksa
SHA-256 untuk memetakan versi soal. Skor guru dan prediksi OOF dari ZIP E54.
Nomor soal sama bisa mempunyai instruksi berbeda: lihat Metrik per Versi.

Tidak ada training, refit, pemilihan GPU/CPU, tuning ambang atau analisis test.
Tidak mengubah cache/model/ZIP sumber. Laporan hanya agregat, tanpa ID/teks
atau prediksi individual. Source asli tetap privat.

Hasil: ZIP berisi Excel dengan Ringkasan OOF, Metrik per Soal, Fokus Org Lang,
Skor per Soal, Metrik per Versi, Confusion per Soal, CE minus Kontrol dan Pola Pasangan.
NRMSE Isi dibagi 3; tiga trait lain dibagi 1. Nilai yang tidak terdefinisi
dan support label1 kecil ditandai. File otomatis diunduh setelah selesai.

**Diagnostik ini bukan eksperimen E57 atau hipotesis baru.**
'''),nbformat.v4.new_code_cell(code)])
    notebook.metadata={'colab':{'name':'Diagnostik_E54_OOF_Per_Soal.ipynb'},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'aes_diagnostic':{'experiment':'E54_OOF_only','training':False,'source_script_sha256':hashlib.sha256(source.encode()).hexdigest(),'expected_original_input_sha256':'0fe6e114b209dc38a1d997043897192a374c263facea756639aae3d79896f331'}}
    nbformat.validate(notebook)
    for name in ['notebooks/diagnostics/Diagnostik_E54_OOF_Per_Soal.ipynb','eksperimen/03_tiga_input_multi_trait/notebooks/Diagnostik_E54_OOF_Per_Soal.ipynb']:
        path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(nbformat.writes(notebook)+'\n')
    print('Built one isolated code cell; no torch/transformers/GPU init; source SHA',notebook.metadata.aes_diagnostic.source_script_sha256)
if __name__=='__main__':build()
