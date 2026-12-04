"""Contiguous learning sections: preserve original notebook order and every line."""
def process_sections(cells):
 by_role={c['role']:c for c in cells};support=by_role['e41_architecture_support'];lines=support['source'].split('\n')
 def start(anchor):return next(i for i,l in enumerate(lines,1) if l.startswith(anchor))
 def whole(*roles):return [dict(cell=by_role[r]['index'],start=1,end=len(by_role[r]['htmlLines'])) for r in roles]
 def part(first,last=None):return [dict(cell=support['index'],start=1 if first is None else start(first),end=len(lines) if last is None else start(last)-1)]
 specs=[
 ('Runtime dan konfigurasi','Persiapan','Menyiapkan pustaka, impor, checkpoint, folder dan pengaturan dasar E48.',whole('dependency_setup','imports','base_settings','e48_settings')),
 ('Teks, token dan window','Definisi helper','Membersihkan teks, menyusun konteks soal/referensi, membagi jawaban panjang dan membentuk mask.',part(None,'def release(')),
 ('Encoder dan embedding BGE','Definisi helper','Memuat encoder/tokenizer serta menghitung fitur frozen BGE per jawaban.',part('def release(','def split_rubric_sections(')),
 ('Deskriptor dan embedding rubrik','Definisi helper','Membaca empat deskriptor rubrik dan membuat vektor BGE yang digunakan jalur rubrik.',part('def split_rubric_sections(','class ScalarMix(')),
 ('Arsitektur fusion dan head trait','Definisi model','ScalarMix per trait → RoBERTa768 + proyeksi BGE256 → concat1024 → head analitik dan attention.',part('class ScalarMix(','class WeightEMA:')),
 ('EMA, optimizer dan bobot loss','Definisi training','Menyiapkan salinan EMA, kelompok learning rate dan bobot kategori Organisasi.',part('class WeightEMA:','def gwet_ac2(')),
 ('Utilitas metrik, file dan seed','Definisi helper','Mendefinisikan AC2, penulisan workbook/ZIP serta seed. Pemanggilan ekspor berada di bagian akhir.',part('def gwet_ac2(')),
 ('Dataset, target dan split grup','Definisi data','Membaca data, menyusun empat target + subtotal dan membagi grup development/test serta lima fold.',whole('joint_data_helpers')),
 ('Model joint dan mesin prediksi','Definisi model & evaluasi','FusionJoint menambah head subtotal. JointEngine menghubungkan input dengan model. Loss dan metrik dibedakan di sini.',whole('joint_models')),
 ('Training, lima fold dan refit','Definisi training','Ikuti forward → loss → backward → optimizer → EMA, validasi, cache, OOF dan prosedur refit/test.',whole('joint_training')),
 ('Tabel hasil dan prediksi baru','Definisi laporan','Menyiapkan tabel prediksi, total per siswa, ekspor laporan dan fungsi inferensi; belum menjalankan semuanya.',whole('joint_reports')),
 ('Pencarian dan kontrak E48','Definisi pencarian','Ruang TPE, kelompok optimizer, verifikasi acuan, penguncian seleksi, laporan dan pengunduh input E48.',whole('e48_search_space','e48_optimizer','e48_reference','e48_search','e48_reports','e48_input_helpers')),
 ('Siapkan input dan data run','Eksekusi','Bagian pemanggilan: memperoleh input, membaca rubrik, menyiapkan data/split dan kontrak run.',whole('prepare_e48')),
 ('Ekstraksi fitur frozen','Eksekusi','Menghitung atau memuat fitur BGE jawaban serta vektor rubrik sebelum pencarian model.',whole('frozen_features')),
 ('Jalankan pencarian dan seleksi','Eksekusi','Memanggil pencarian, membaca OOF dan mengunci resep terpilih serta epoch refit. Arsip memilih E48_00_control.',whole('run_hpo','selection')),
 ('Refit final dan evaluasi test','Eksekusi','Melatih resep yang sudah dikunci pada seluruh development, kemudian memprediksi dan mengevaluasi test.',whole('final_refit_test')),
 ('Ekspor dan unduh hasil','Eksekusi','Merangkai laporan E48 dan mengunduh artefak Excel/ZIP dari Colab.',whole('export')),
 ('Inferensi jawaban baru','Eksekusi opsional','Menggunakan bobot final tersimpan untuk input tiga teks baru; evaluasi membutuhkan skor acuan.',whole('new_prediction')),
 ]
 sections=[dict(id='process-'+str(i+1),number=i+1,title=title,kind=kind,description=desc,ranges=ranges) for i,(title,kind,desc,ranges) in enumerate(specs)]
 expected=[(c['index'],i) for c in cells for i in range(1,len(c['htmlLines'])+1)]
 actual=[(r['cell'],i) for s in sections for r in s['ranges'] for i in range(r['start'],r['end']+1)]
 assert actual==expected,'Process sections must cover every source line exactly once, in notebook order.'
 return sections
