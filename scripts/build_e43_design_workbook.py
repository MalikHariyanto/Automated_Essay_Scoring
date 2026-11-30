"""Publish a reviewable E43 research design, never individual student data."""
import json
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/skripsi'
FOLDER=DOC/'bukti/e43'


def build():
    book=Workbook();book.remove(book.active)
    def sheet(name,headers,rows,widths=None):
        ws=book.create_sheet(name);ws.append(headers);ws.freeze_panes='A2';ws.sheet_view.showGridLines=False
        for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='17365D');cell.font=Font(bold=True,color='FFFFFF');cell.alignment=Alignment(wrap_text=True,vertical='top')
        for row in rows:
            assert len(row)==len(headers),(name,row)
            ws.append(row)
        for i,row in enumerate(ws.iter_rows(min_row=2),2):
            ws.row_dimensions[i].height=90 if name in ['Paper','Rancangan','Batas Bukti'] else 58
            for cell in row:
                cell.alignment=Alignment(wrap_text=True,vertical='top')
                if i%2==0:cell.fill=PatternFill('solid',fgColor='EDF3F8')
                if isinstance(cell.value,str) and cell.value.startswith('https://'):cell.hyperlink=cell.value;cell.font=Font(color='0563C1',underline='single')
        for i in range(1,len(headers)+1):ws.column_dimensions[get_column_letter(i)].width=(widths or [30]*len(headers))[i-1]
        ws.auto_filter.ref=ws.dimensions
        return ws
    sheet('Mulai',['Bagian','Isi'],[
        ['Status','Hasil pengguna E43 selesai5fold TeslaT4:meanB RMSE0,418381/QWK0,515863. Paket belum menggantikan E41/E40;filter literatur tetap bersyarat.'],
        ['Tujuan','Uji satu paket jalur khusus4trait pada S3, kontrol E41; CEoff, bukan gabungprediksi eksperimen.'],
        ['Bukti sumber','Pisahkan venueQ1/Q2 dari bukti mekanisme spesifik. CorpusQ1 tidak membuktikan BiGRU atau angka hyperparameter.'],
        ['Jendela','30Nov2021–30Nov2026;SJRberbasisScopusQ1–Q3/SINTA1–2 dan topik analitik langsung.'],
        ['Akses','Crossref/OpenAlex/ACL/SCImago langsung ditolak proxy; sumber GitHub penulis/penerbit dan mirrorSJR dibaca. Tidak verifikasi Scopus artikel secara langsung.'],
        ['Risiko','Rawtext case/punctuation sudah dipertahankan. Angka heuristik bukan labelkesalahan. Efek antartrait mungkin karena encoder bersama.'],
        ['Peta','Baca Rancangan,Paper,Bukti Indeks,Batas Bukti. DesainMD menyimpan formula dan gate lengkap.'],
    ],[25,115])
    obs=json.loads((FOLDER/'observasi_development.json').read_text())
    rows=[['Cakupan',obs['scope']],['Jumlah',obs['n']]]
    rows += [[k,v] for k,v in obs.items() if k not in ['scope','n','quantiles']]
    rows += [[f'{feature}:q{q}',v] for feature,quantiles in obs['quantiles'].items() for q,v in quantiles.items()]
    sheet('Observasi',['Ukuran','Nilai / batas'],rows,[42,110])
    text=(DOC/'RANCANGAN_E43_TRAIT_SPECIFIC.md').read_text()
    def markdown_table(marker):
        block=text.split(marker,1)[1];lines=[];started=False
        for line in block.splitlines():
            if line.startswith('|'):
                started=True
                if not set(line.replace('|','').replace('-','').replace(':','').strip()):continue
                lines.append([x.strip() for x in line.strip('|').split('|')])
            elif started:break
        return lines[0],lines[1:]
    h,r=markdown_table('## Paket E43 yang direkomendasikan untuk diuji')
    sheet('Rancangan',h,r,[18,48,75,65,65])
    rows=[
        ['Kontrol','E41','Run pengguna; belum konfirmasi seed'],['Objective','weightedMSE normalized;CEseluruhtrait0','Resep E41'],
        ['LR encoder','5e-6','Resep E41'],['BGE','frozen;proyeksi1e-4','Resep E41'],['LR modul lama','1e-4','Resep E41'],['LR rubrik','3e-5','Resep E41'],['LR semua modul baru','3e-5','Pilot lokal; bukan optimum paper'],
        ['Isi residual','Linear768→64,biasFalse,weight0','49.152parameter terukur'],['Org sequence','Linear768→64+GELU;BiGRU32/arah,1layer;terminalstates64;Linear64→64biasFalse0','72.128parameter terukur; dropoutbaru0,1 di luarGRU'],['Lang residual','8→32+GELU+dropout0,1→64;finalbiasFalse0','2.336parameter terukur'],['Mech residual','10→32+GELU+dropout0,1→64;finalbiasFalse0','2.400parameter terukur'],['Total baru','126.016parameter terukur','Hitungan terverifikasi pada model CPU; bukan optimum paper'],
        ['Batch','micro1,efektif8','E41'],['Epoch/patience','25/5','E41'],['Optimizer','AdamW,weightdecay0,01,warmup10%,linear,clip1','E41'],['EMA','cap0,99,offset10','E41'],['Seed/split','44→45–49;split2026,5fold','E41;tanpa seed/fold khusus'],['Scaler fitur','fit hanya training fold,std0→1','Engineering anti-leakage'],['Pooling','Dedup token overlap;mask hanya answer;kalimatberurutan','Tidak silenttruncate'],['Refit/test/HPO','Tidak dijalankan E43','Validasi development dulu'],
    ]
    sheet('Hyperparameter',['Komponen','Rancangan','Asal / batas'],rows,[32,78,72])
    sjr='https://github.com/ikashnitsky/sjrdata/blob/f7ed8273edd350cfd36db0a4832a5ce1542cf77f/data-raw/sjr-journal/sjr_journals-2026.parquet'
    sheet('Paper',['ID','Tahun','Identitas','DOI / URL','Status indeks','Dukungan','Batas'],[
        ['ELL',2023,'Crossley dkk. Measuring second language proficiency using the ELLIPSE Corpus. IJLCR9(2),248–269','https://doi.org/10.1075/ijlcr.22026.cro','SJR2023 Q1 Linguistics/Q2 Education','6trait analitik dan rubrik, termasuk cohesion/grammar/conventions','Corpus/rubrik; bukan bukti BiGRU/meanpool atau hyperparameter'],
        ['CHOI26',2026,'Hongseok Choi;Myeong-Cheol Kang;Jin Seong;Jin-Xia Huang. Exploring Zero-Shot Essay Scoring: From Feature-Based to LLM-Based Approaches. Data Mining and Knowledge Discovery40(3)','https://doi.org/10.1007/s10618-026-01193-z','VenueQ1 terbaru tersedia2025;metadata menurut repositori penulis;fulltextpenerbit belum dibaca','README:EASY length/vocabularydiversity/grammarquality;eval_prompt trait organization/grammar/conventions,ASAP++/ELLIPSE','Tidak membuktikan8/10fitur lokal atau BiGRU;Q1 2025 bukanQ1 2026;efek/hyperparameter belum diekstrak'],
        ['PERS24',2024,'S.A.Crossley;P.Baffour;Y.Tian;A.Franklin;M.Benner;U.Boser. A large-scale corpus for assessing written argumentation:PERSUADE2.0. Assessing Writing61','https://www.sciencedirect.com/science/article/pii/S1075293524000588','SJR2024Q1 Education/Linguistics;metadata dari penulis','Argumentasi/discourse elements dan skor efektivitas','Bukan4trait paralel identik;DOI belum diverifikasi;tidak menguji BiGRU E43'],
        ['TMES25',2025,'Jiong Wang;Jie Liu. T-MES:Trait-Aware Mix-of-Experts Representation Learning for Multi-trait Essay Scoring. COLING1224–1236','https://aclanthology.org/2025.coling-main.81/','KuartilQ1–Q3 BELUM terbukti;tidak dihitung inti lolos','Metadata+abstrak primer:representasi khusustrait dan MoE','Pendukung teknis, bukan justifikasi indeks sesuai syarat'],
        ['GRAM24',2024,'Kosuke Doi;Katsuhito Sudoh;Satoshi Nakamura. Automated Essay Scoring Using Grammatical Variety and Errors with Multi-Task Learning and Item Response Theory. BEA316–329','https://aclanthology.org/2024.bea-1.26/','KuartilQ1–Q3 BELUM terbukti;tidak dihitung inti lolos','Metadata+abstrak primer:fitur grammar,holistik+grammartask','Tidak menjadikan alatgrammarInggris valid untukIndonesia atau8fiturpermukaan sebagai grammar correctness'],
    ],[15,12,85,65,65,70,80])
    data=json.loads((FOLDER/'sjr_venue_extract.json').read_text())
    rows=[[r['title'],r['year'],r['issn'],r['sjr_best_quartile'],r['categories'],sjr,data['warning']]for r in data['rows']]
    sheet('Bukti Indeks',['Venue','Tahun SJR','ISSN','Bestquartile','Kategori','Snapshot','Batas'],rows,[47,15,25,18,68,70,85])
    features=[('Kebahasaan',x)for x in ['log1p jumlahkata','mean panjangkata','std panjangkata','type-tokenratio casefold','hapaxratio','mean katapersegmen','std katapersegmen','rasio kata berulang berurutan']]+[('Mekanik',x)for x in ['proporsi segmen awalhurufkecil','rasio hurufkapital','rasio kataallcaps','proporsi segmen berakhiran.!?','tandabaca per100kata','rangkaian tandabacaberulang','spasi sebelum tandabaca','tandabaca+huruf tanpa spasi','rangkaian spasi ganda','ketidakseimbangan kurung/kutip']]
    sheet('Fitur',['Trait','Indikator kandidat','Batas'],[[t,f,'Adaptasi lokal;tanpa labelguru;scalertrainingfold;indikator bukan labelkesalahan.']for t,f in features],[20,65,90])
    sheet('Batas Bukti',['Bagian','Ketentuan'],[
        ['Belum fullfilter','Maskedmean/BiGRU belum didukung langsung paper multi-trait5tahun dengan kuartil terverifikasi. Rancangan belum dinyatakan memenuhi semua syarat.'],
        ['Keputusan teknik','Empat modul adalah adaptasi lokal berhipotesis;tidak boleh dilabeli resep dari paper tanpa bukti.'],
        ['Publikasi','SJR adalahlevelvenue. Choi2026 memakaiQ1 2025 terakhirtersedia, bukan klaim kuartil2026 atau Scopus artikel diperiksa.'],
        ['Eksekusi','Run pengguna selesai5foldT4,93,58menit,1070OOF;belum test atau bukti perbaikan menyeluruh. Lihat register/checkpointE43.'],
        ['Pengujian','Baselineeval/RNG,parser/scaler/maskoverlap/gradien/optimizer/EMA/cache/ZIP wajib diuji sebelumrilis.'],
        ['Evaluasi paket','Lima foldE41 sama;A-A/B-B;laporkansemuametrik+recallkelas+joint. Paketmembaik tidak membuktikan tiapmodulbermanfaat.'],
        ['Klaimfusion','Paket khususS3 menang tidak mengisolasi manfaatRoBERTa+BGE;butuh kontrol/ablasi yang sesuai.'],
        ['Privasi','Hanya agregatdevelopment,bukan teks/ID/skorper siswa;testtidak dianalisis.'],
    ],[30,130])
    source=json.loads((FOLDER/'sumber.json').read_text())
    sheet('Sumber',['Repositori','Commit','Path','SHA256 sumber','URL'],[[r['repo'],r['commit'],r['path'],r['sha256'],r['url']]for r in source['sources']],[40,45,35,70,90])
    book.properties.title='Rancangan E43 dan bukti literatur AES multi-trait'
    target=DOC/'Rancangan_E43_Trait_Specific_dan_Bukti.xlsx';book.save(target)
    check=load_workbook(target,read_only=True,data_only=True)
    assert len(check.sheetnames)==9 and check['Fitur'].max_row==19 and check['Paper'].max_row==6
    print(target.relative_to(ROOT),'sheets',check.sheetnames)

if __name__=='__main__':build()
