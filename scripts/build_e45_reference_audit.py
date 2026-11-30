"""Audit existing AES references; does not assert a new experiment is approved."""
from pathlib import Path
import csv
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
ROOT=Path(__file__).resolve().parents[1]
def build():
    with (ROOT/'docs/skripsi/bukti/paper.tsv').open() as f:
        papers={r['ID']:r for r in csv.DictReader(f,delimiter='\t')}
    options=[
      ('TRA','Prioritas teknis 1; belum lolos filter indeks','Pertanyaan sub-trait dari rubrik → jawaban LLM menjadi fitur → regressor tiap trait','Mengganti fitur permukaan dengan bukti yang terkait rubrik guru; belum implementasi E45','QWK0,595 vsProTACT0,575 ASAP;ELLIPSE0,530. Angka dari Excel pertama, belum verifikasi ulang tabel fulltext','Model LLM7–9B dari README; LR/hidden/batch scorer belum terbukti; jangan mengarang angka','https://github.com/Sohaila-se/TRATES/tree/215fa00c709617d2dd0662b983ef9f4d42fc69ea'),
      ('CHOI26','Prioritas jurnal 1; Q1 venue2025 dari snapshot, fulltext masih perlu','CAnUSe: LLM pairwise comparison + uncertainty-aware self-training; EASY: length/diversity/grammar','Kandidat teacher/supporting evidence; bukan sekadar normalisasi jalur; belum ditetapkan untukS3','README penulis menyatakan kompetitif, angka rinci belum diperiksa; tidak membawa klaim numerik','LR/ambang uncertainty/koefisien belum terbukti; tanpa fulltext belum siapkode','https://github.com/hongking9/exploring_zero_shot_aes/tree/70b9369ba877cbc24766a20a4b271a34fc1074bb'),
      ('PRO','Relevan langsung; kuartil belum terbukti','Prompt attention, topic-coherence, intertrait attention, trait-similarity loss','Sebagian ide sudah diadaptasi proyek; bukan alasan mengulang attention yang sama','AngkaQWK0,575 dari perbandingan di Excel/TRATES, bukan replikasi proyek','Kode penulis:0,7MSE+0,3traitsimilarity;CNN/LSTM/GloVe, bukan langsung koefisien cocokRoBERTa','https://github.com/doheejin/ProTACT/tree/403814318fe854dd6dc1959dbd005b9ab330e0c9'),
      ('WAN','Relevan langsung; kuartil dan resep belum terbukti','Trait routing gates + scoring consistency','Kandidat pemisahan representasi trait; perlu fullmetode sebelumadaptasi','Hanya abstrak yang diperiksa pada sumber sebelumnya; belum angka','Jumlah expert/LR/bobot loss belum diverifikasi','https://aclanthology.org/2025.findings-emnlp.142/'),
      ('TMES25','Relevan langsung; kuartil belum terbukti','Trait-aware mixture of experts + diversity + trait correlation','Kandidat mengurangi salingganggu trait; tidak mengaku semuaMoE cocokS3','Abstrak mendukung ide; angka dan ablasi belum diperiksa','Jumlah expert/gate/bobot belum terkonfirmasi','https://aclanthology.org/2025.coling-main.81/'),
      ('ELL','Venue/tahun lolos sesuai register; bukan teknologi improvement','Corpus/rubrik enamtrait','Acuan konstruk dan evaluasi; tidak membuktikan modul baru','Corpus sekitar6500esai; bukan benchmark modelE45','Tidak memberi resepRoBERTa','https://doi.org/10.1075/ijlcr.22026.cro'),
      ('GARC','Venue/tahun lolos sesuai register; konteks marketing perlu batas','Rubric decision protocol, LLM scoring stability','Bisa mendukung protokol rubrik; bukan bukti selftrainingS3','Stabilitas sesi bukan agreement model terhadapguru','Temperature0,1 untukLLM; bukan LRencoder','https://doi.org/10.3390/educsci15080946'),
    ]
    w=Workbook();w.remove(w.active)
    def sheet(name,header,rows):
        s=w.create_sheet(name);s.append(header)
        for row in rows:s.append(row)
        s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
        for c in s[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='17365D')
        for row in s.iter_rows(min_row=2):
            for c in row:c.alignment=Alignment(wrap_text=True,vertical='top')
        for col in s.columns:s.column_dimensions[col[0].column_letter].width=48
        for r in range(2,s.max_row+1):s.row_dimensions[r].height=110
    sheet('Baca dahulu',['Topik','Hasil audit'],[
      ('Tanggal','30 November 2026, Asia/Bangkok'),
      ('Acuan diperiksa','Brainstorming_Referensi_AES_MultiTrait.xlsx: identitas/indeks/teknologi/hyperparameter/hasil; Register_Bukti_AES_MultiTrait.xlsx:Paper dan indeks; Acuan_Referensi_2_AES_E17A_E17B_E17C.md'),
      ('Kesalahan sebelumnya','Ada kandidat paper. Tidak lolos verifikasi indeks tidak sama dengan tidak ada referensi. E45 checkpointrelatif/normalisasi/gain belum diterima sebagai resep paper.'),
      ('Dua syarat terpisah','Relevansi dan bukti metode harus diperiksa; venue bertahun/kuartil juga harus tepat. Reputasi ACL tidak menggantikan syarat Q1–Q3 pengguna.'),
      ('Akses sekarang','README Choi diambil langsung rawGitHub. RepositoriTRATES/ProTACT tersedia lokal. Crossref/OpenAlex/SCImago dan api.github.com gagalCONNECT403 oleh kebijakanlingkungan; tidak dicoba bypass.'),
      ('Status E45','Audit awal mendahului kode. Pengguna kemudian mengotorisasi adapterpairwise dari ideChoi2026;lihat sheet ImplementasiE45. Tidak mengklaim angka baru optimum atau fullpaper sudahterverifikasi.'),
      ('Koreksi rentang waktu','2021 perlu bulan publikasi: pada30Nov2026, artikel sebelum30Nov2021 di luar jendela5tahun bergulir.2023–2026 kandidat di sini berada dalamrentang.'),
      ('Setting lama Excel','BagianE14 di Excel pertama mencatat resep historis yang kemudian dikoreksi pengguna. Jangan mengambil patience2/maxepoch10 sebagai training terbaru; ikuti kodeE41/E44.'),
    ])
    rows=[]
    for key,status,tech,adapt,result,hp,url in options:
        p=papers[key]
        rows.append([key,p['Judul'],p['Penulis'],p['Tahun'],p['Venue'],p['DOI / URL'],p['Tahun SJR'],p['Kuartil / kategori'],status,tech,adapt,result,hp,url,p['Batas penerapan']])
    sheet('Audit paper dan teknologi',['ID','Judul','Penulis','Tahun','Venue','DOI','Tahun buktiindeks','Kuartil','Putusan audit','Teknologi menurut sumber','Hubungan keproyek','Hasil dan provenance angka','Hyperparameter dan batas','Sumber metode','Batas lama register'],rows)
    sheet('Keputusan audit awal',['Usulan sebelumnya','Bukti langsung sesuai filter','Keputusan saat audit sebelum kode'],[
      ('LayerNorm + gain fitur','Belumterverifikasi di sumberyangdiperiksa','Tidakdipromosikan sebagai resep paper atau dimasukkan kodeE45'),
      ('Checkpoint normalizedMSE','Alasanmetodologislokal; bukan metodepaperterpilih','Bukan penggantiteknologi paper;E45belumditetapkan'),
      ('Fitur bukti rubrik alaTRATES','Ada metode/artefak langsung,indeksbelumterbukti','Prioritasteknis;perluverifikasiindekssebelumpakai sebagai paperinti'),
      ('CAnUSe/EASY Choi2026','READMEpenulisdanvenueQ1SJR2025tersedia;fulltextbelum','Prioritasjurnal untukpendalamanmetode;belumresep implementasi siap'),
    ])
    sheet('Implementasi E45',['Komponen','Nilai / rancangan','Asal dan batas'],[
      ('Student','Struktur,arsitektur,LR,EMA,MSEguru,CE0,checkpointA/B E41','Resep proyek E41; bukan klaim terbaikseluruhmetrik'),
      ('Teacher','Qwen/Qwen2.5-1.5B-Instruct lokalFP16;revisionmain,resolvedcommitdicatat','Modelpilotlokal,bukan pilihanmodel yangdiverifikasidariChoi'),
      ('Pembacaan v2','Alasan singkat lalu PILIHAN: A/B; probabilitas pada token keputusan aktual, termasuk spasi','Perubahan prompt dan pembacaan lokal; kualitas pretrained perlu diperiksa pada GPU pengguna'),
      ('Preflight v2','Dua kandidat per trait, maksimal delapan; berhenti dan simpan audit bila tidak ada pasangan lolos','Budget pemeriksaan lokal; kandidat preflight dipakai ulang; cache versi lama tetap terpisah'),
      ('Idepaper','Rubricpairwiseassessmentdanuncertainty-awarelearning','Choi2026,CAnUSe;READMEpenulis/venueQ1SJR2025snapshot,fulltextbelum'),
      ('Adaptasiproyek','Auxlogisticrankingexpectedscore0–1;labelgurutetaptargetutama','Bukanreplikasi selftrainingCAnUSe'),
      ('Penyaringan','DuaorderA/BdanB/Akonsisten;conditionalconfidence>=0,75','Ambanglocal;softmaxduaopsibukanketidakpastianterkalibrasi'),
      ('Budget','32pasanganpertrait/fold;maxprompt4096token;toolongdiskip','Pilotlokal;tidakmemotongjawaban'),
      ('Losspair','Lambda0,02;suhu0,25;satupasangsaatbatchindex%4==0','Seluruhangkaadaptasilokal,bukanhasilBayesianHPO/paper'),
      ('Leakage','Teacherhanyatrainingfold;tanpavalidation/test;tidakadaAPIteksatauCosine','Cacheterikatdatatrain/rubrik/model/prompt;trainingfoldterikathashpasangan'),
      ('Status','Log v1: 87 order_inconsistent,41 low_confidence,0 too_long; belum training S3. Pembacaan v2 siap diuji','UjiCPUfixtureterpisahdariklaimperbaikanmetrik;lihatVERIFIKASI_KODE.md'),
    ])
    dest=ROOT/'docs/skripsi/Audit_Referensi_dan_Kandidat_E45.xlsx';w.save(dest)
    check=load_workbook(dest,read_only=True);assert check['Audit paper dan teknologi'].max_row==8
    print(dest.relative_to(ROOT))
if __name__=='__main__':build()
