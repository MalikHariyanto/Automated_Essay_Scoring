"""Package the two existing standalone learning HTML files for direct download."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
FILES={
 '01_Ruang_Belajar_AES.html':'belajar/sidang-7-hari/index.html',
 '02_Penjelasan_Kode_E48.html':'downloads/Belajar_Kode_E48_MultiTrait.html',
}
README='''PAKET BELAJAR AES E48 — HTML OFFLINE

1. Ekstrak seluruh ZIP terlebih dahulu.
2. Buka 01_Ruang_Belajar_AES.html memakai Chrome/Edge/Firefox.
   Pilih menu Research gap & paper untuk tiga daftar pustaka.
3. Buka 02_Penjelasan_Kode_E48.html untuk kode dan sticky note E48.
   Pilih Kode + sticky note, lalu Layar penuh. Mode Semua blok dibagi
   18 proses dengan menu lompat proses dan posisi cell/baris.

Keduanya file HTML utuh, bukan Markdown. Tidak perlu instalasi atau kunci.
Materi bekerja offline. Tautan sumber paper/GitHub membutuhkan internet.
Catatan belajar tersimpan di browser: gunakan ekspor backup secara berkala.
Status bukti indeks yang belum terverifikasi ditandai pada kartu paper.
'''
def build():
 target=ROOT/'downloads/Paket_Belajar_E48_Dua_HTML.zip'
 with ZipFile(target,'w',compression=ZIP_DEFLATED) as arc:
  for name,source in FILES.items():
   raw=(ROOT/source).read_bytes();assert raw.lstrip().lower().startswith(b'<!doctype html>')
   info=ZipInfo(name,(2026,12,4,0,0,0));info.compress_type=ZIP_DEFLATED;arc.writestr(info,raw)
  info=ZipInfo('BUKA_DULU.txt',(2026,12,4,0,0,0));info.compress_type=ZIP_DEFLATED;arc.writestr(info,README.encode())
 with ZipFile(target) as arc:
  assert sorted(arc.namelist())==sorted([*FILES,'BUKA_DULU.txt']);assert arc.testzip() is None
  for name,source in FILES.items():assert arc.read(name)==(ROOT/source).read_bytes()
 print(str(target.relative_to(ROOT)),target.stat().st_size,'bytes; two HTML verified; no Markdown')
if __name__=='__main__':build()
