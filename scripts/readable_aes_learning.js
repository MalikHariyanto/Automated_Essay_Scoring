// Materi baru memakai komponen pembaca, animasi dan kanvas sticky note E48.
function aesTable(headers, rows) {
  const box=node('div',undefined,'e48-evidence'),table=node('table'),head=node('thead'),body=node('tbody'),tr=node('tr');
  box.tabIndex=0;
  headers.forEach(h=>tr.append(node('th',h)));head.append(tr);table.append(head);
  rows.forEach(row=>{const r=node('tr');row.forEach(value=>r.append(node('td',typeof value==='object'?JSON.stringify(value):String(value??'—'))));body.append(r)});
  table.append(body);box.append(table);return box;
}
function aesSourceButton(label, name, occurrence=0) {
  const button=node('button',label,'btn');
  button.addEventListener('click',()=>{const target=D.targets[name];if(target)jumpCode(target.cell,target.line)});
  return button;
}
function aesCard(title, text) {
  const card=node('div',undefined,'reading-card');card.append(node('b',title),node('p',text));return card;
}
function aesVocabulary() {
  const box=node('div',undefined,'reading-list');
  for(const term of ['Fitur','Label','Parameter model','Hyperparameter','Argumen fungsi']){
    const card=aesCard(term,D.glossary[term][1]);card.append(termButton(term));box.append(card);
  }
  return box;
}
function modelDiagram() {
  const box=node('div',undefined,'diagram');box.append(node('h3','Alur model · klik komponen untuk melihat kode'));
  const paths=[
    ['S1',[['X gabungan','pair_content_windows'],['RoBERTa 768','encoder'],['Mean CLS + LayerNorm','SingleEncoderJoint.forward'],['4 MLP trait 768 → 256 → 1 + subtotal','SingleEncoderJoint.__init__']]],
    ['S2',[['X gabungan','pair_content_windows'],['BGE frozen 1024 + L2','paired_pretrained_values'],['LayerNorm + 4 MLP trait 1024 → 256 → 1 + subtotal','SingleEncoderJoint.forward']]],
    ['S3',[['RoBERTa + ScalarMix per trait','ScalarMix.forward'],['BGE frozen → proyeksi 256','MultiTraitModel.__init__'],['Concat 768 + 256 = 1024','MultiTraitModel.forward'],['Empat head 1024 → 64','PromptAwareHeads.trait_state'],['Intertrait + kategori 5/3/3/3','PromptAwareHeads.finish']]],
  ];
  for(const [name,parts] of paths){const row=node('div',undefined,'diagram-row');row.append(node('b',name));parts.forEach(([label,target],i)=>{if(i)row.append(node('span','→'));const button=aesSourceButton(label,target);if(name==='S3')button.classList.add('fusion');row.append(button)});box.append(row)}
  box.append(node('p','Semua jalur membaca soal + kunci + empat rubrik + jawaban. S3 memakai dua encoder independen lalu fusion. Head subtotal adalah keluaran tambahan; pemilihan epoch hanya memakai empat trait.'));
  return box;
}
function renderGuide() {
  const chapter=D.chapters[state.chapter],root=$('guideContent');
  root.replaceChildren(node('p',chapter.goal,'chapter-summary'));
  if(state.chapter===0)root.append(aesVocabulary());
  if([0,5,9,10,11].includes(state.chapter))root.append(modelDiagram());
  const steps=node('div',undefined,'reading-list');
  chapter.read.forEach((body,index)=>steps.append(aesCard(String(index+1).padStart(2,'0')+' · '+chapter.labels[index],body)));
  root.append(steps);
  if(state.chapter===0)root.append(aesTable(['Objek','Contoh pada kode','Apa yang berubah?'],D.taxonomy));
  if(state.chapter===5){
    root.append(aesTable(['Komponen','Ukuran/keluaran','Jenis'],D.architecture));
    root.append(aesCard('Lima keluaran model, empat trait utama','Empat skor trait + satu subtotal auxiliary. Best epoch memakai empat trait; loss masih menyertakan subtotal. Ketiga skenario mempunyai empat head trait terpisah serta cabang subtotal tambahan. S1/S2 memakai hidden 256 dan sigmoid; S3 hidden 64, attention dan expected category score.'));
  }
  if(state.chapter===6)root.append(aesTable(['Tahap','Data yang dipakai','Tujuan'],D.trainingStages));
  const tools=node('div',undefined,'scenario-tags'),code=node('button','Buka kode & sticky note →','btn primary');
  code.onclick=()=>setTab('code');
  const notebook=node('button','Unduh notebook sumber','btn');
  notebook.onclick=()=>{const raw=atob(D.notebookBase64),bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));download(bytes,D.studySource.filename,'application/x-ipynb+json')};
  tools.append(code,notebook);root.append(tools,node('p','Penjelasan mengikuti notebook '+D.studySource.commit.slice(0,7)+'. Baris kode disimpan utuh; catatan belajar berada di luar source. Hasil penelitian menunggu paket hasil pengguna.','privacy-note'));
}
function renderOutputs() {
  const root=$('outputContent');root.replaceChildren(node('h3','Hasil penelitian menyusul'),
    node('p','Buku ini memuat kode dan penjelasan, tanpa mengisi angka hasil S1/S2/S3. Log parsial atau angka dari eksperimen lama tidak dijadikan hasil akhir notebook ini.'),
    aesTable(['Berkas setelah run selesai','Isi yang bisa dibaca'],D.outputFiles),
    aesCard('Urutan membaca hasil','Mulai dari Ringkasan_Penelitian.xlsx, lanjut metrik per trait dan prediksi guru-versus-model, lalu riwayat lima fold dan refit. TRAIN online, TRAIN model final, OOF dan TEST dibaca terpisah.'),
    aesCard('Mengapa angka hasil tidak diisi sekarang','Tanpa paket hasil lengkap, buku tidak menentukan skenario terbaik atau menyimpulkan model sudah baik. Contoh tensor/rumus pada catatan hanya menjelaskan mekanisme, bukan nilai siswa atau hasil run.'));
  root.append(aesSourceButton('Lihat fungsi ekspor hasil','export_report'));
}
function renderExcel() {
  const root=$('pane-excel');root.replaceChildren(node('h3','Konfigurasi efektif dan cara membaca laporan'),
    node('p','Angka berikut adalah pengaturan program sebelum training, bukan hasil penelitian. Kolom dasar dipisahkan dari konfigurasi efektif setelah configure_scenario.'),
    aesTable(['Skenario','Arsitektur singkat','Encoder yang dilatih'],D.scenarios),
    aesTable(['Kelompok','Key','Nilai dasar','S1 efektif','S2 efektif','S3 efektif','Fungsi pada program'],D.hyperparameters.map(h=>[h.group,h.key,h.base,h.S1,h.S2,h.S3,h.meaning])),
    node('h3','Parameter model dan hyperparameter adalah objek berbeda'),aesVocabulary(),
    node('h3','Rencana lima fold dan refit'),aesTable(['Tahap','Latih','Validasi','Uji','Aturan epoch'],D.foldPlan),
    node('h3','Hasil penelitian belum dimuat'),node('p','Tidak ada tabel metrik final yang diisi dengan angka arsip E48. Paket hasil run akan menjadi sumber pembaruan berikutnya.'),
    aesTable(['Berkas','Kegunaan'],D.outputFiles));
}
