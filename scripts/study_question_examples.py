"""Concrete teaching examples for technical defense questions; not research predictions."""
SOURCE='https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/7287f040fe2fcad48f3d1e5b0e9b757a6822c89d/skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb'
MLP='''### Bayangkan prosesnya

Encoder mengubah jawaban menjadi deret angka. Angka-angka itu disebut **fitur**: representasi yang dihitung jaringan, bukan nilai guru dan bukan otomatis ukuran yang bisa dinamai “tata bahasa” atau “panjang jawaban”.

**“Memetakan fitur ke keluaran” berarti menghitung sebuah skor dari deret angka itu menggunakan bobot yang dipelajari.** Pada satu head S3,1024angka fitur diolah menjadi256angka hidden, kemudian satu angka prediksi. Empat head mengerjakan empat aspek.

| Langkah satu head | Masuk | Keluar | Apa yang terjadi? |
|---|---|---|---|
| Linear pertama |1024angka |256angka | Kombinasi fitur dengan bobot dan bias |
| GELU |256angka |256angka | Mengubah respons agar tidak hanya berupa garis lurus |
| Dropout |256angka |256angka | Sebagian aktivasi dinolkan saat training |
| Linear terakhir |256angka |1angka | Perkiraan skor trait pada skala normalisasi |

### Kode pendek untuk memahami ukuran

Ilustrasi struktur satu head, bukan seluruh forward S3. Belum dilatih; jangan menafsirkan nilainya sebagai skor esai.

```python
import torch
from torch import nn

head = nn.Sequential(
    nn.Linear(1024, 256),  # 1024 fitur -> 256 angka perantara
    nn.GELU(),           # jumlah angka tetap 256
    nn.Dropout(0.30),     # aktif hanya ketika model training
    nn.Linear(256, 1),    # 256 angka -> 1 perkiraan skor
)
fitur = torch.zeros(2, 1024)  # contoh ukuran: 2 jawaban
print(head(fitur).shape)      # torch.Size([2, 1])
```

### Contoh hitung dua fitur

Ini penyederhanaan satu neuron Linear, **bukan satu MLP lengkap**: fitur=[0,2;0,8], bobot=[0,5;1,0], bias=0,1. Hasilnya0,2×0,5+0,8×1,0+0,1=1,0. Jika bobot berubah, hasil bisa berubah meskipun fitur masukannya sama.

Pada model asli, bobot dipelajari dengan membandingkan prediksi terhadap empat skor guru melalui loss. Fitur tiap trait, residual konteks soal, dan intertrait attention juga ikut memengaruhi prediksi; contoh kecil ini hanya menjelaskan arti operasi Linear.

**Jejak kode asli:** `CommonAttentionModel.__init__` membentuk `trait_heads`; `CommonAttentionModel.forward` memakai hidden dan residual sebelum empat regresor. Output linear dikembalikan ke domain Isi0–4/lain0–2.
'''
TENSOR='''### N dan D: hitung baris dan kolom

Bayangkan tabel angka: **satu baris mewakili satu jawaban**, satu kolom mewakili satu komponen fitur. N adalah jumlah baris jawaban; D jumlah angka fitur per jawaban. D bukan panjang jawaban dalam kata dan bukan otomatis jumlah trait.

Ilustrasi2jawaban×3fitur, bukan fitur nyata siswa:

| Jawaban | Fitur1 | Fitur2 | Fitur3 |
|---|---:|---:|---:|
| A |0,2 |0,8 |−0,1 |
| B |0,7 |0,1 |0,4 |

```python
x = [[0.2, 0.8, -0.1],   # satu jawaban A, tiga angka
     [0.7, 0.1,  0.4]]   # satu jawaban B, tiga angka
N = len(x)     # 2 jawaban
D = len(x[0])  # 3 komponen fitur tiap jawaban
print(N, D)    # 2 3
```

### Hubungkan dengan model skripsimu

| Tensor | Contoh shape untuk8jawaban | Arti |
|---|---|---|
| Fitur satu trait S1 |[8,768] |8jawaban,768fitur masing-masing |
| Fitur satu trait S2/S3 |[8,1024] |8jawaban,1024fitur |
| Hidden satu trait |[8,256] |8jawaban,256angka perantara |
| Keluaran satu head |[8,1] |1skor untuk tiap jawaban |
| Empat keluaran akhir |[8,4] |Isi,Organisasi,Kebahasaan,Mekanik |

Jika fitur keempat trait ditumpuk, bentuknya bisa[N,4,D]. Angka4di tengah berarti empat trait, bukan empat siswa. N dihitung pada tahap representasi yang dibahas: tensor token/window dapat memiliki sumbu tambahan, sedangkan output akhir per jawaban tetap[N,4].

**Jejak kode asli:** `JointEngine.pooled_role` menggabungkan window per jawaban; `CommonAttentionModel.forward` menghasilkan empat skor; `JointEngine.predict` memeriksa matriks prediksi.
'''
TRAINING='''### Ikuti satu perkiraan skor

Anggap fitur x=[0,2;0,8], bobot w=[0,5;1,0], bias0,1. Target ilustrasi2. Contoh ini **satu neuron Linear dengan SGD**, bukan training penuh AES, bukan AdamW asli dan bukan skor siswa penelitian.

| Langkah | Perhitungan ilustrasi | Artinya |
|---|---|---|
| Forward |ŷ=0,2×0,5+0,8×1+0,1=1 | Menghitung prediksi memakai bobot sekarang |
| Loss |(1−2)²=1 | Mengukur kesalahan terhadap target |
| Backward |grad_w=[−0,4;−1,6],grad_b=−2 | Menghitung perubahan error jika bobot/bias digeser |
| Optimizer |w_baru=[0,54;1,16],b_baru=0,3 | Memperbarui bobot menggunakan LR0,1 |
| Forward berikutnya |ŷ_baru=1,336;loss_baru≈0,440896 | Perkiraan mendekati target pada contoh ini |

```python
# Ilustrasi sederhana, dapat dijalankan tanpa library ML
x, w, b, target = [0.2, 0.8], [0.5, 1.0], 0.1, 2.0
pred = sum(a * v for a, v in zip(x, w)) + b   # forward
loss = (pred - target) ** 2                  # loss
grad_pred = 2 * (pred - target)              # backward
grad_w = [grad_pred * a for a in x]
grad_b = grad_pred
lr = 0.1
w = [v - lr * g for v, g in zip(w, grad_w)]  # optimizer
b = b - lr * grad_b
pred_baru = sum(a * v for a, v in zip(x, w)) + b
print(round(pred_baru, 3))                   # 1.336
print(round((pred_baru-target)**2, 6))       # 0.440896
```

**Gradien** adalah turunan: seberapa sensitif loss terhadap perubahan kecil suatu parameter. Pada contoh ini gradien negatif membuat update menaikkan bobot; arah update dihitung, bukan ditebak oleh model.

### Bentuk operasinya di training skripsimu

```python
# Skema ringkas; bukan salinan seluruh loop training
pred = engine.forward(batch)  # model membaca teks -> 4 skor
loss = (pred - target).square().mean()  # rumus MSE empat trait
loss.backward()              # hitung gradien parameter
optimizer.step()             # perbarui bobot yang dilatih
```

Loop asli memakai akumulasi gradien,mixed precision,clipping,AdamW,scheduler danEMA. `joint_loss` memakai empat target normalisasi; contoh SGD tadi hanya memperlihatkan hubungan antarproses. Saat inferensi, forward diperlukan; label,backward danoptimizer tidak diperlukan.

**Jejak kode asli:** `train_joint`, `joint_loss`, `joint_optimizer_groups`, `WeightEMA.update`.
'''
ACTIVATION='''### Mengapa Linear saja belum cukup?

Linear menghitung kombinasi fitur dengan bobot dan bias. Jika hanya menumpuk Linear, hasilnya tetap bisa disederhanakan menjadi satu transformasi Linear.

Contoh satu angka: layer1 h=2x+1; layer2 y=3h+4. Jika digabung,y=3(2x+1)+4=6x+7. Layer bertambah, tetapi bentuk hubungan tetap garis lurus.

GELU di antaranya membuat y=3×GELU(2x+1)+4, yang umumnya tidak bisa disederhanakan menjadi ax+b. Jaringan dapat mempelajari pola respons yang lebih beragam. Ini membantu kemampuan pemodelan, tetapi tidak menjamin hasil uji lebih baik tanpa evaluasi.

```python
from torch import nn
hidden = nn.Sequential(
    nn.Linear(1024, 256),
    nn.GELU(),  # mengubah respons angka hidden
)
# Jumlah 256 tidak berubah oleh GELU; nilai-nilainya berubah.
```

Pada kode final,GELU berada pada hidden empat MLP. Layer skor terakhir tetap Linear1,tanpa sigmoid. Jangan menyebut GELU sebagai proses pembulatan kategori.
'''
PARAMETERS='''### Bedakan yang berubah karena belajar

Pada ilustrasi skor=w1×fitur1+w2×fitur2+b,w1,w2 danb adalah parameter. Optimizer mengubah nilainya setelah melihat loss. LR menentukan besar langkah update; LR adalah hyperparameter, bukan bobot fitur.

| Objek skripsimu | Contoh | Dipelajari optimizer? |
|---|---|---|
| Parameter |Linear.weight/bias,ScalarMix,gamma,alpha |Ya jika trainable |
| Hyperparameter |LR,rank4,hidden256,seed42,dropout0,30 |Ditetapkan sebelum fit |
| Fitur |Angka hasil encoder/fusion dari teks |Dihitung ulang; bukan nama lain bobot |
| Label |Empat nilai guru |Acuan loss/evaluasi |

```python
# Ilustrasi: jumlah parameter satu Linear dengan bias
D_in, D_out = 1024, 256
jumlah = D_in * D_out + D_out
print(jumlah)  # 262400 bobot+bias, bukan 262400 siswa
```

Pada S2,backbone BGE frozen. MLP/ScalarMix/attention di atasnya masih belajar. Pada S1/S3,bobot RoBERTa juga dilatih. Lihat `joint_optimizer_groups` untuk parameter yang masuk optimizer.
'''
NORMALIZATION='''### Normalisasi target bukan mengubah penilaian guru

Ilustrasi guru[3,2,1,2]. Bagi menurut rentang[4,2,2,2] → target_norm[0,75;1;0,5;1]. Jika pred_norm=[0,70;0,90;0,55;0,95],pred_raw=[2,8;1,8;1,1;1,9].

```python
guru = [3, 2, 1, 2]
rentang = [4, 2, 2, 2]
target_norm = [y / s for y, s in zip(guru, rentang)]
pred_norm = [0.70, 0.90, 0.55, 0.95]  # ilustrasi
loss = sum((p-y)**2 for p,y in zip(pred_norm,target_norm))/4
pred_raw = [p*s for p,s in zip(pred_norm,rentang)]
print(target_norm)  # [0.75, 1.0, 0.5, 1.0]
print(round(loss, 6))  # 0.004375
```

Itu MSE empat elemen satu jawaban ilustrasi. Loss batch merata-ratakan semua jawaban×4trait. Tidak ada target atau loss subtotal. Prediksi raw dipakai untuk RMSE/Pearson; salinan kategorinya untuk QWK/AC2.
'''
FUSION='''### Ikuti ukuran fitur, bukan membayangkan encoder ketiga

```text
RoBERTa:768angka ──────────────────┐
BGE:1024angka -> proyeksi256angka ├-> concat1024angka
                                 └-> interaksi LMF1024angka
hasil = concat + alpha * interaksi
```

Concat menyusun dua deret berdampingan. LMF mempelajari interaksi faktor antara dua deret,kemudian menambahkannya melalui alpha. Contoh dua fitur ilustratif: r=[0,2;0,8],b=[0,4];concat=[0,2;0,8;0,4]. Interaksi bukan sekadar menyalin nilai itu sekali lagi; bobot faktor menentukan kombinasi perkaliannya.

Model asli memakai rank4 dan interaksi1024dimensi yang dinormalisasiL2×32. Alpha awal0 berarti kontribusi residual belum masuk; alpha dilatih lewat loss. Alpha bukan persentase otomatis dan bukan output skor siswa.

**Jejak kode asli:** `ResidualLowRankFusion.forward`. Dua tokenizer tetap terpisah; fusion terjadi sesudah encoding.
'''
ATTENTION='''### Dua jenis pembobotan yang berbeda

**Prompt attention:** representasi soal menjadi query untuk memilih bagian jawaban yang relevan. Ilustrasi tiga token memiliki bobot[0,6;0,3;0,1];konteks=0,6×v1+0,3×v2+0,1×v3. Bobot ilustrasi ini bukan hasil attention penelitian.

**Intertrait attention:** hidden Organisasi dapat menerima konteks dari hidden Isi,Kebahasaan danMekanik. Sumbernya representasi model,bukan nilai guru tiga trait itu. Diagonal ditutup supaya jalur tetangga tidak hanya membaca dirinya sendiri.

**ScalarMix** membobot layer, bukan token: jika bobot4layer sama,mula-mula setiaplayer memperoleh1/4,kemudian dapat berubah karena training.

| Komponen | Yang dibobot |
|---|---|
| ScalarMix |Empat layer terakhir encoder |
| Prompt attention |Representasi token jawaban berdasarkan soal |
| Intertrait attention |Hidden tiga trait lain |

Lihat `ScalarMix.forward`,`LayerTokenPooling.forward` dan`CommonAttentionModel.forward`. Bobot attention menunjukkan operasi komputasi,belum menjadi alasan nilai yang tervalidasi secara kausal.
'''
ENCODER='''### Dari tulisan menjadi angka fitur

Teks dibagi tokenizer menjadi potongan token; tiap token diubah encoder menjadi deret angka yang mempertimbangkan konteks. RoBERTa menghasilkan768angka pertoken danBGE1024. Angka ke-1 bukan otomatis “nilai Isi”; maknanya dipelajari bersama banyak komponen.

```text
soal + kunci + jawaban
    -> tokenizer checkpoint masing-masing
    -> ID token dan mask
    -> hidden states encoder
    -> ScalarMix/attention/mean window
    -> fitur per jawaban dan trait
```

S1 menggunakan RoBERTa saja,S2BGE saja,S3keduanya. Frozen berarti bobot backbone BGE tidak diperbarui; modul setelahnya tetap belajar. Fine-tuning berarti bobot RoBERTa ikut diperbarui menggunakan loss tugas AES.

Window panjang512/1024 termasuk specialtoken,overlap128. Mean antarwindow mengembalikan beberapa jendela satu jawaban menjadi satu representasi pertrait. Window bukan siswa tambahan.
'''
CV='''### Contoh membedakan data latih dan evaluasi

Development2130dibagi lima fold. Saat fold1 menjadi validasi430jawaban,1700lainnya dipakai training. Pada fold berikutnya bagian validasi berganti. Gabungan hasil validasi menjadi OOF2130tanpa setiap jawaban dilatih oleh model fold yang memprediksinya.

```text
5 CV pada development
    -> best epoch tiap fold
    -> ceil(median best epoch)
    -> refit pada semua2130development
    -> evaluasi560jawaban test
```

Ilustrasi bestepoch[2,3,4,5,6] memberi median4,lalu refit4epoch. Ini contoh aturan,bukan bestepochCV asli S3. Refit aktual S1=5,S2=10,S3=4. Test tidak memilih epoch;holdout historis yang pernah diamati membatasi klaim konfirmasi.
'''
METRICS='''### Jangan campur angka yang dibaca

Ilustrasi guru[1,2,3] danprediksi[2,3,4] mempunyai Pearson1 tetapiRMSE1:urutannya searah,namun setiap prediksi bergeser1poin. Ini contoh matematika,bukan distribusi trait yang dipaksakan ke semua domain.

Untuk satu jawaban ilustratif,guru[3,2,1,2] danmodelkategori[3,1,2,2] mempunyai total sama8,tetapi hanya2dari4trait tepat. QWK/AC2 tidak dihitung sebagai2/4;mereka memakai pasangan kategori seluruh sampel dan koreksi peluang.

S3 test:1914/2240keputusantrait=85,45%;324/560jawaban seluruhtraittepat=57,86%. QWK0,441157 danAC2 0,970685 adalah koefisien, bukan kedua persentase tadi.

Lihat `four_metrics`,`category_values`,berkas CSV/JSON agregat pada bagian teori,danExcel04. RMSE/Pearson memakai prediksi kontinu tanpa clip;QWK/AC2 memakai salinan kategori sesuai aturan.
'''
LABELS='''### Teks masuk model; skor guru menjadi pembanding

```text
soal + kunci + jawaban -> forward -> 4 prediksi
4 skor guru ---------------------> loss saat training
```

Jika nilai Organisasi guru untuk jawaban yang dinilai dimasukkan ke attention,model menerima petunjuk target yang seharusnya dicari. Pada kode final,attention memakai hidden model;guru hanya dipakai setelahforward untuk loss atau metrik.

Rubrik tetap menentukan domain0–4/0–2 dan arti kategori. Deskriptornya tidak ditokenisasi pada model final. Checksum memeriksa versi file;validasi rentang memeriksa legalitas angka;keduanya tidak membuktikan guru tidak pernah salah.
'''

def walkthrough(question):
    q=question.lower()
    if '[n,d]' in q or 'arti tensor' in q or 'shape' in q:return 'tensor',TENSOR
    if 'forward, loss' in q or 'backward' in q or ('apa' in q and 'optimizer' in q):return 'training',TRAINING
    if 'mlp' in q or 'fitur ke keluaran' in q:return 'mlp',MLP
    if 'aktivasi' in q or 'sigmoid' in q or 'linear' in q:return 'activation',ACTIVATION
    if 'parameter' in q or 'wd dan warmup' in q:return 'parameters',PARAMETERS
    if 'normalisasi' in q or ('loss' in q and 'label' not in q):return 'normalization',NORMALIZATION
    if any(s in q for s in ['fusion','concat','alpha','dua encoder','tiga encoder','metode ini']):return 'fusion',FUSION
    if 'attention' in q or 'scalarmix' in q:return 'attention',ATTENTION
    if any(s in q for s in ['token','encoder','frozen','projection','model dari nol','urutan teks','ai, ml']):return 'encoder',ENCODER
    if any(s in q for s in ['oof','refit',' cv','split','fold','test','epoch']) and not any(s in q for s in ['hasil','qwk','trait','akurasi']):return 'cv',CV
    if any(s in q for s in ['qwk','ac2','rmse','pearson','benar','accuracy','metrik','recall','trait mana']):return 'metrics',METRICS
    if any(s in q for s in ['rubrik','label','bocor','nol','input model','unit analisis','target']):return 'labels',LABELS
    return None,''

def enrich(question,answer):
    kind,extra=walkthrough(question)
    if kind=='mlp' and question.lower().startswith('apa itu mlp'):
        answer='MLP mengolah deret angka fitur dari encoder menjadi perkiraan skor. Misalnya,satu head S3 menerima1024angka, mengolahnya menjadi256angka hidden dengan GELU, lalu menghasilkan1angka skor trait. Bobot pengolahnya dipelajari dari kesalahan prediksi terhadap skor guru.'
    if kind=='tensor':
        answer='[N,D] berarti tabel angka dengan N baris jawaban dan D kolom fitur. Contohnya[8,1024] berarti8jawaban,masing-masing memiliki1024angka fitur;ini bukan8siswa atau1024kata. Empat skor akhir model mempunyai bentuk[8,4].'
    if kind=='training':
        answer='Forward menghitung prediksi dengan bobot sekarang. Loss mengukur selisih terhadap target. Backward menghitung gradien,yaitu sensitivitas error terhadap parameter. Optimizer memakai gradien untuk memperbarui bobot,sehingga prosesbelajar dapat mengubah prediksi berikutnya.'
    if extra:extra+='\n\n**Lanjut ke bukti implementasi:** [notebook final terpin]('+SOURCE+'). Kode mini di atas adalah contoh belajar yang diberi label, bukan pengganti seluruh forward/training final.'
    return answer,extra,kind
