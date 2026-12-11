"""AES-first content aligned to SKRIPSI MALIK HARIYANTO, uploaded 11 December."""
from pathlib import Path
import json,re,hashlib
R=Path(__file__).resolve().parents[1];T=R/'templates/aes_study';S=R/'belajar/sidang-7-hari'
RQ1='Bagaimana performa model gabungan BGE-M3 dan RoBERTa dibandingkan dengan RoBERTa yang di-fine-tuning dan BGE-M3 yang dibekukan dalam memprediksi skor esai per dimensi berdasarkan penilaian guru?'
RQ2='Bagaimana performa dan pola kesalahan model gabungan pada setiap dimensi penilaian esai berdasarkan rubrik guru?'
def align():
    lessons=json.loads((T/'visual-lessons.json').read_text())
    l=lessons[0];l['title']='Apa yang diteliti dalam skripsi AES ini?'
    l['definition']='Skripsi ini membandingkan tiga model penilaian esai Bahasa Indonesia dan menganalisis kesalahan empat skor analitik terhadap skor guru. Pembahasan mengikuti dua pertanyaan penelitian pada Bab I, bukan teori umum program studi.'
    l['concepts']=[
      {'term':'Masalah AES','meaning':'Memprediksi skor kualitas jawaban esai menurut rubrik, bukan sekadar menentukan apakah kata pada jawaban sama dengan kunci.', 'research':['Masukan berupa soal, kunci jawaban, dan jawaban siswa. Skor guru sudah tersedia, tetapi kemampuan model gabungan mengikuti skor itu harus diuji terhadap encoder tunggal. Ketidakseimbangan kategori membuat kesalahan skor rendah perlu diperiksa; tidak cukup membaca satu angka agregat. Acuan: Bab I, Subbab 1.2.1.']},
      {'term':'Dua pertanyaan penelitian','meaning':'Pertanyaan pertama membandingkan S1/S2/S3; pertanyaan kedua menelusuri performa dan kesalahan setiap trait.', 'research':[RQ1,RQ2,'Tujuan pengujian adalah RMSE, Pearson, QWK dan AC2 pada empat dimensi. Implementasi Streamlit merupakan penyajian pendukung, bukan pengganti evaluasi model. Acuan: 1.2.3 dan1.3.1.']},
      {'term':'Hipotesis dan kesimpulan','meaning':'Hipotesis model gabungan diuji menggunakan hasil, bukan dibenarkan karena LMF sudah dipilih sebagai rancangan final.', 'research':['Hipotesis: gabungan representasi dapat memperbaiki prediksi dibanding encoder tunggal. S3 memiliki macro QWK uji0,4412, sangat dekat S1 0,4403; S1 lebih baik dalam RMSE, Pearson dan AC2. Hipotesis keunggulan menyeluruh belum didukung secara konsisten. Acuan: 4.2.12 dan5.1.']}]
    l['steps']=[{'title':'Kenali tugas','explanation':'Satu jawaban menerima empat skor: Isi, Organisasi, Kebahasaan dan Mekanik.'},{'title':'Bandingkan model','explanation':'S1RoBERTa, S2BGE frozen dan S3ResidualLMF memakai data dan fold yang sama.'},{'title':'Periksa kesalahan','explanation':'Baca metrik pertrait, kategori rendah, confusion matrix dan pembanding mayoritas.'},{'title':'Jawab rumusan','explanation':'Simpulkan pola hasil pertrait dan batas hipotesis, termasuk metrik yang tidak dimenangkan S3.'}]
    l['example']='Jika dua jawaban mendapat jumlah skor sama, kualitas per aspek tetap bisa berbeda. Label ilustratif [4,1,1,2] dan [2,2,2,2] sama-sama berjumlah8, tetapi masalah pembelajarannya berbeda. Angka ini ilustrasi, bukan data siswa.'
    l['trap']='Model gabungan tidak otomatis menang, dan satu total yang tepat tidak menjamin keempat skor aspek tepat.'
    l['quiz']={'question':'Apa yang terutama diuji skripsi ini?','options':['Perbandingan model AES dan pola kesalahan empat trait','Teori umum program studi','Kepuasan pengguna aplikasi'],'answer':0,'explanation':'Dua pertanyaan penelitian membahas performa S1/S2/S3 dan pola kesalahan per dimensi. Kepuasan pengguna belum diukur.'}
    l=lessons[2];l['title']='Rubrik AES: mengapa empat skor?'
    l['definition']='AES holistik memberi satu skor keseluruhan. AES multi-trait mempertahankan penilaian beberapa aspek agar perbedaan Isi, Organisasi, Kebahasaan dan Mekanik tetap terlihat.'
    l['concepts']=[{'term':'Holistik dan multi-trait','meaning':'Jumlah empat skor adalah ringkasan; skor analitik menjelaskan aspek yang berbeda.','research':['Model final menghasilkan empat skor melalui empat MLP. Tidak ada head total atau loss total. Jumlah empat nilai boleh ditampilkan sebagai informasi tetapi tidak menggantikan evaluasi masing-masing dimensi. Acuan: 3.2.5 dan2.1.23.']},{'term':'Empat dimensi rubrik','meaning':'Isi berkaitan dengan substansi jawaban; Organisasi dengan susunan gagasan; Kebahasaan dengan penggunaan bahasa; Mekanik dengan ejaan, tanda baca dan kapitalisasi.','research':['Domain Isi adalah0–4; Organisasi, Kebahasaan dan Mekanik0–2. Deskriptor rubrik tetap acuan guru dan penafsiran label. Detail pemberian tiap kategori mengikuti Rubrik_AES.xlsx, bukan definisi yang dibuat ulang oleh model. Acuan: 3.2.4.']},{'term':'Target guru dan keluaran model','meaning':'Label guru menjadi target supervised learning; model menghasilkan perkiraan empat skor dari teks.','research':['Nol sah dan semua2690jawaban dipertahankan. Deskriptor rubrik tidak dienkode. Nilai guru tidak dipakai sebagai token, query attention atau skor trait lain yang dibocorkan ke forward. Pada inferensi, skor guru tidak diperlukan. Acuan: 3.2.4–3.2.5.']}]
    l['steps']=[{'title':'Baca aspek','explanation':'Pahami arti Isi, Organisasi, Kebahasaan dan Mekanik dari rubrik sumber.'},{'title':'Baca kategori','explanation':'Isi0–4; tiga trait lain0–2. Nol sah, berbeda dari label kosong.'},{'title':'Pelajari empat target','explanation':'MSE membandingkan empat prediksi normalisasi dengan empat skor guru. Total bukan target tambahan.'},{'title':'Evaluasi per aspek','explanation':'Hitung empat metrik pada tiap trait, lalu rata-ratakan metrik sejenis untuk ringkasan makro.'}]
    l['example']='Ilustrasi satu jawaban: guru[3,2,1,2], model kategori[3,1,2,2]. Total keduanya8, tetapi Organisasi dan Kebahasaan berbeda. Jadi total yang sama tidak membuktikan jawaban dinilai benar pada seluruh aspek.'
    l['trap']='Rubrik mengatur makna kategori; model tetap belajar dari pasangan teks dan label. Jangan mengklaim deskriptor rubrik dibaca encoder pada kode final.'
    l['quiz']={'question':'Guru[3,2,1,2] dan model[3,1,2,2] mempunyai total sama. Apakah empat trait tepat?','options':['Tidak; dua trait berbeda','Ya karena totalnya sama','Tidak dapat dibandingkan karena empat head'],'answer':0,'explanation':'Organisasi dan Kebahasaan salah walaupun total keduanya8. Evaluasi pertrait mempertahankan informasi ini.'}
    # Turn the generic database questions in this lesson into rubric questions.
    l['defense']=[{'question':'Mengapa tidak cukup satu skor total?','answer':l['example'],'evidence':'Bab II2.1.23 dan BabIII3.2.5'},{'question':'Apakah model membaca teks rubrik?','answer':l['concepts'][2]['research'][0],'evidence':'BabIII3.2.4–3.2.5'}]
    # Make the result chapter answer both research questions explicitly.
    lessons[9]['title']='Hasil skripsimu: model mana unggul pada aspek apa?'
    lessons[9]['definition']='Bab IV membandingkan OOF dan uji, lalu menelusuri kesalahan per trait. Perhatikan perubahan urutan model antarmetrik dan perbedaan kemampuan mengenali kategori rendah.'
    lessons[9]['concepts'][2]['research'] += ['Pada uji, QWK Isi dan Mekanik tertinggi pada S1, Organisasi tertinggi pada S2, dan Kebahasaan tertinggi pada S3. Macro QWK tertinggi S3 tidak berarti semua traitnya terbaik. Acuan:4.2.3.']
    lessons[10]['title']='Menjawab sidang tentang penelitian AES'
    lessons[11]['title']='Presentasikan masalah, metode dan hasil AES'
    # No SI/DB theory is carried as a research focus in examples or per-chapter questions.
    for lesson in lessons:
        for q in lesson.get('defense',[]):
            if q['question']=='Mengapa penelitian ini termasuk Sistem Informasi?':
                q.update(question='Apa tugas AES dalam skripsi Anda?',answer='Memprediksi empat skor analitik jawaban esai Bahasa Indonesia dari soal, kunci dan jawaban siswa, lalu membandingkan hasil S1/S2/S3 serta pola kesalahannya terhadap skor guru.',evidence='Bab I1.2.1–1.2.3')
    (T/'visual-lessons.json').write_text(json.dumps(lessons,ensure_ascii=False,indent=2)+'\n')
    # Rebuild all visible theory from the aligned lesson objects so no obsolete chapter survives.
    text=['# Materi skripsi Automated Essay Scoring — LMF','Acuan naskah: SKRIPSI MALIK HARIYANTO.docx, unggahan11Desember2026. Fokus materi adalah AES multi-trait; program studi hanya konteks akademik. Naskah asli tidak diubah.']
    for i,lesson in enumerate(lessons,1):
        text+=['\n## Bab '+str(i)+' — '+lesson['title'],lesson['definition']]
        for c in lesson['concepts']:text+=['### '+c['term'],c['meaning'],*c['research']]
        text+=['### Contoh',lesson['example'],'### Cara membaca dengan benar',lesson['trap'],'### Latihan sidang terkait']
        for q in lesson.get('defense',[]):text+=['**'+q['question']+'**',q['answer'],'Bukti: '+q['evidence']]
    (S/'02-Materi-Inti.md').write_text('\n\n'.join(text)+'\n')
    raw=(S/'03-Bank-Pertanyaan.md').read_text();qs=[]
    for section in re.split(r'(?m)^## ',raw)[1:]:
        group,body=section.split('\n',1)
        for m in re.finditer(r'(?m)^\d+\. \*\*(.*?)\*\*\s*(.*)$',body):
            q,a=m.groups()
            if q in ['Mengapa ID siswa bukan primary key?','Mengapa nama sekolah/soal berulang?','Sudah 3NF?']:continue
            if 'Sistem Informasi' in q:
                q='Apa tugas AES dalam skripsi Anda?';a='Model memperkirakan empat skor analitik untuk satu jawaban esai dari teks soal, kunci dan jawaban. Penelitian menguji perbandingan tiga sistem serta pola kesalahan per trait terhadap guru. Bukti:BabI1.2.'
            qs.append(('Penelitian AES' if group=='Fokus SI' else group,q,a))
    extra=[('Apa rumusan masalah yang harus dijawab?',RQ1+' '+RQ2+' Acuan:1.2.3.'),('Mengapa penilaian multi-trait diperlukan?','Isi, Organisasi, Kebahasaan dan Mekanik menangkap aspek berbeda. Jumlah skor dapat sama walau kesalahan peraspek berbeda; karena itu metrik utama dihitung pertrait, lalu dirata-ratakan.'),('Apakah hipotesis gabungan terbukti?', 'Belum didukung secara konsisten pada seluruh ukuran. S3 unggul tipis pada macroQWK uji, sedangkan S1 unggul pada RMSE,Pearson danAC2; QWK OOF S1 juga lebih tinggi. Acuan:4.2.12 dan5.1.'),('Apakah satu baris merupakan esai argumentasi panjang?', 'Satu baris adalah satu jawaban atas satu dari10soal Bahasa Indonesia, bukan otomatis karangan argumentasi lima paragraf. Ada269siswa dan2690jawaban dari empat sekolah. Acuan:3.2.1.'),('Trait mana dimenangkan setiap model pada uji?', 'Menurut QWK uji: Isi danMekanik padaS1, Organisasi padaS2, Kebahasaan padaS3. Hasil makro tertinggi tidak berarti kemenangan seluruhdimensi. Acuan:4.2.3.'),('Mengapa pembanding mayoritas penting pada AES ini?', 'Distribusi skor dominan kategori tinggi. Pembanding mayoritas sudah dapat menghasilkanAC2 sekitar0,9644 tetapiQWK0. Model perlu dinilai dari kemampuan menangkap perbedaan skor dan kategori rendah, bukan hanya banyak prediksi kategori tinggi yang tepat. Acuan:4.2.6 dan5.1.')]
    existing={q for _,q,_ in qs}
    qs += [('Skripsi terbaru',q,a) for q,a in extra if q not in existing]
    lines=['# Tanya jawab skripsi AES multi-trait','Materi mengikuti masalah, rancangan dan hasil naskah terbaru. Pertanyaan program studi atau database umum tidak dijadikan pokok bahasan.'];group=None
    for i,(g,q,a) in enumerate(qs,1):
        if g!=group:lines+=['## '+g];group=g
        lines+=[str(i)+'. **'+q+'** '+a]
    (S/'03-Bank-Pertanyaan.md').write_text('\n\n'.join(lines)+'\n')
    p=S/'01-Jadwal-dan-Cara-Belajar.md';s=p.read_text()
    for a,b in [('dataset, statistik dasar dan database','dataset, rubrik dan penilaian multi-trait'),('Primary key dan foreign key','Penskoran holistik dan multi-trait'),('Redundansi dan normalisasi database','Empat dimensi rubrik guru'),('Gambar skema relasional sebagai ilustrasi','Jelaskan contoh total sama, skor pertrait berbeda'),('penguji database','penguji tentang rubrik AES'),('perbedaan normalisasi database, fitur, target dan error','perbedaan normalisasi target, prediksi kontinu dan kategori'),('Tanya jawab database/kode','Tanya jawab rubrik/encoder/LMF')]:s=s.replace(a,b)
    p.write_text(s)
    p=S/'05-Sumber-dan-Batas.md';s=p.read_text().replace('multi-trait/dataSI','AES multi-trait')
    if '## Naskah terbaru sebagai acuan' not in s:
        s+='\n\n## Naskah terbaru sebagai acuan\n\nSKRIPSI MALIK HARIYANTO.docx yang diunggah11Desember2026 menjadi acuan masalah, dua pertanyaan penelitian(1.2.3), data(3.2), metode(3.4–3.8), pola hasil(4.2) dan simpulan(5.1). Materi belajar merangkum dan menjelaskan; DOCX pribadi tidak diunggah ulang atau diedit. Nomor subbab berasal dari naskah ini, bukan perkiraan halaman PDF.\n'
    p.write_text(s)
    app=T/'app.js';s=app.read_text().replace('Bab database, metode dan pertanyaan sidang','Rubrik AES, metode dan pertanyaan sidang').replace('Cari “database”, “hasil”, “novelty”…','Cari “rubrik”, “LMF”, “QWK”…')
    s=s.replace('Kenali penelitianmu dari alasan memilih masalah sampai cara kerja model. Satu topik kecil, satu pemahaman yang bisa dijelaskan.','Pahami skripsi AES-mu: tiga skenario model, empat skor rubrik, cara training, hasil dan pola kesalahan. Satu topik kecil, satu pemahaman yang bisa dijelaskan.')
    app.write_text(s)
    app.write_text(app.read_text().replace('class="qa-answer"','class="qa-answer article"'))
    p=T/'lessons.js';s=p.read_text();a=s.index(' if(id===3)return ');b=s.index('\n if(id===6)',a)
    s=s[:a]+''' if(id===3)return `<div class="database-map" role="img" aria-label="Empat dimensi skor satu jawaban esai"><h3>Satu jawaban, empat aspek</h3><div class="entity-row"><div class="entity"><b>ISI</b><span>0–4 · substansi jawaban</span></div><div class="entity"><b>ORGANISASI</b><span>0–2 · susunan gagasan</span></div></div><div class="entity-row"><div class="entity"><b>KEBAHASAAN</b><span>0–2 · penggunaan bahasa</span></div><div class="entity"><b>MEKANIK</b><span>0–2 · ejaan dan tanda baca</span></div></div><p>Empat skor dinilai terpisah. Total0–10 adalah penjumlahan informasi, bukan head kelima.</p></div>`;'''+s[b:]
    s=s.replace("id===3?'Relasi yang bisa ditelusuri.'","id===3?'Dari rubrik ke empat target.'")
    s=s.replace('Rincian teori & bukti.','Teori, perhitungan & sumber.').replace('Materi lengkap tetap tersedia. Buka satu topik saat kamu ingin mendalami definisi, rumus, atau batasnya.','Buka satu topik utuh: definisi → mekanisme atau rumus → contoh → cuplikan kode atau angka → sumber dan batas bukti. Contoh ilustrasi ditandai terpisah dari hasil penelitian.')
    s=s.replace('<p>${esc(q.answer)}</p><p><strong>Bukti yang dibuka:', '<p>${esc(q.answer)}</p>${q.explanation||\'\'}<p><strong>Bukti yang dibuka:')
    p.write_text(s)
    print('Aligned original Ruang Belajar with AES thesis:',len(qs),'questions,14chapters; no database chapter.')
if __name__=='__main__':align()
