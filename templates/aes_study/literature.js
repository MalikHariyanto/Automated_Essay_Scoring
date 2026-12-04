const Literature=(()=>{
 let tab='gap',query='',status='all',page=0,group='all',metric='QWK';
 const tabs=[['gap','Research gap'],['hyper','Dasar hyperparameter'],['evaluation','Metrik multi-trait'],['standards','Standar & sumber']];
 const field=(label,value)=>'<div><dt>'+esc(label)+'</dt><dd>'+esc(value??'Belum diverifikasi')+'</dd></div>';
 function paperCard(p){
  const idx=p.index, badge=p.status==='venue_verified'?'Venue terverifikasi':p.status==='foundation_old'?'Fondasi di luar lima tahun':'Indeks belum terverifikasi';
  return '<details class="lit-paper"><summary><span class="lit-paper-id">'+esc(p.id)+' · '+esc(p.year)+'</span><strong>'+esc(p.title)+'</strong><span class="lit-status">'+badge+'</span></summary><div class="lit-detail"><dl class="lit-fields">'+field('Penulis',p.authors)+field('Venue',p.venue)+field('Tahun terbit',p.year)+field('Kuartil dan kategori',idx?idx.categories:'Bukti kuartil belum tersedia')+field('Tahun bukti indeks',idx?idx.year:'Belum terverifikasi')+field('Source ID / ISSN',idx?idx.source_id+' / '+idx.issn:'Belum terverifikasi')+'</dl><h3>Apa yang diteliti</h3><p>'+esc(p.finding)+'</p><h3>Hubungannya dengan penelitianmu</h3><p>'+esc(p.use)+'</p><h3>Lingkup dan batas penerapan</h3><p>'+esc(p.limit)+'</p><h3>Bukti yang tersedia</h3><p>'+esc(p.evidence)+'</p><p><a target="_blank" rel="noopener noreferrer" href="https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/bf29723a6da5ab00ee81944a20b1331023599919/docs/snapshots/paper_library_data.json">Koleksi catatan pembacaan PDF ↗</a> · <a target="_blank" rel="noopener noreferrer" href="https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/bf29723a6da5ab00ee81944a20b1331023599919/docs/skripsi/bukti/paper.tsv">Register metadata dan bukti ↗</a></p><p><a href="'+esc(p.url)+'" target="_blank" rel="noopener noreferrer">Paper / sumber penulis ↗</a>'+(idx?' · <a href="https://www.scimagojr.com/journalsearch.php?q='+encodeURIComponent(idx.source_id)+'&tip=sid" target="_blank" rel="noopener noreferrer">Profil SJR ↗</a>':'')+'</p></div></details>';
 }
 function toolbar(){
  return '<div class="lit-filters"><label>Cari paper atau istilah<input id="lit-search" type="search" value="'+esc(query)+'" placeholder="Rubrik, RoBERTa, TRATES…"></label><label>Status sumber<select id="lit-status"><option value="all">Semua status</option><option value="venue_verified">Venue terverifikasi</option><option value="pending_index">Indeks belum terverifikasi</option><option value="foundation_old">Fondasi di luar lima tahun</option></select></label></div>';
 }
 function render(){
  const intro={
   gap:'<h2>Bagaimana gap diturunkan?</h2><ol class="lit-chain">'+DATA.literature.gap_chain.map(x=>'<li><strong>'+esc(x.label)+'</strong><p>'+esc(x.text)+'</p></li>').join('')+'</ol><p>Gunakan daftar ini untuk membandingkan apa yang sudah diuji, keterbatasannya, dan alasan solusi S1/S2/S3. Gap ini merupakan sintesis koleksi yang tersedia; bukan klaim bahwa kombinasi tersebut belum pernah diteliti di seluruh literatur.</p>',
   hyper:'<h2>Paper menjelaskan mekanisme. Run E48 mencatat nilainya.</h2><p>Resep E48_00_control dipilih dari delapan konfigurasi dengan objective OOF lima output 0,228224754. Refit berlangsung empat epoch. Setiap entri di bawah memuat nilai arsip, status penggunaan pada source, perannya dan sumber mekanisme atau prosedurnya. Beberapa key hanya metadata warisan; mengubahnya tidak mengubah jalur S3. Konstanta literal ditandai terpisah.</p>',
   evaluation:'<h2>Baca tugas dan protokol sebelum membandingkan angka</h2><p>Proyek menilai Isi, Organisasi, Kebahasaan dan Mekanik. Paper lain dapat memakai trait atau skala berbeda. QWK rata-rata trait dan QWK satu trait dibaca sesuai unitnya.</p><p>Angka TRATES berasal dari catatan pembacaan tabel PDF dalam koleksi. Bukti kuartil prosiding belum tersedia. Kolom error yang belum diekstrak ditandai pada tabel.</p>'
  };
  return header('PUSTAKA PENELITIAN','Dari bukti paper<br>ke keputusan penelitianmu.','Baca research gap, asal hyperparameter, dan hasil multi-trait. Acuan implementasi tetap E48.')+
  '<nav class="lit-tabs" aria-label="Bagian pustaka">'+tabs.map(([id,label])=>'<button data-lit-tab="'+id+'" aria-pressed="'+(tab===id)+'" class="'+(tab===id?'primary':'secondary')+'">'+label+'</button>').join('')+'</nav>'+
  (tab==='standards'?standards():'<section class="card lit-intro">'+intro[tab]+'</section>'+toolbar()+'<div id="lit-results">'+results()+'</div>');
 }
 function matching(role){
  return DATA.literature.papers.filter(p=>p.roles.includes(role)&&(status==='all'||p.status===status)&&[p.id,p.title,p.authors,p.year,p.venue,p.finding,p.use].join(' ').toLowerCase().includes(query.toLowerCase()));
 }
 function results(){
  if(tab==='hyper')return hyper();
  if(tab==='evaluation')return evaluation();
  const rows=matching('gap');
  return '<p class="reading-info">'+rows.length+' paper · buka satu kartu untuk metadata dan uraian</p>'+rows.slice(page*6,page*6+6).map(paperCard).join('')+
  (rows.length?'<div class="lit-pagination"><button class="secondary" id="lit-prev" '+(page===0?'disabled':'')+'>← Sebelumnya</button><span>'+Math.min(page*6+1,rows.length)+'–'+Math.min((page+1)*6,rows.length)+' dari '+rows.length+'</span><button class="secondary" id="lit-next" '+((page+1)*6>=rows.length?'disabled':'')+'>Berikutnya →</button></div>':'<p class="empty">Tidak ada sumber yang sesuai pencarian.</p>');
 }
 function hyper(){
  const groups=[...new Set(DATA.literature.hyperparameters.map(p=>p.group))],allowed=new Set(matching('hyper').map(p=>p.id));
  const rows=DATA.literature.hyperparameters.filter(p=>(group==='all'||p.group===group)&&(status==='all'||allowed.has(p.paper))&&[p.key,p.meaning,p.group,p.value].join(' ').toLowerCase().includes(query.toLowerCase()));
  return '<label class="lit-group">Bagian konfigurasi<select id="lit-group"><option value="all">Semua bagian</option>'+groups.map(g=>'<option>'+esc(g)+'</option>').join('')+'</select></label><p class="reading-info">'+rows.length+' parameter E48 · buka untuk provenance</p>'+
  rows.map(p=>'<details class="lit-parameter"><summary><code>'+esc(p.key)+'</code><strong>'+esc(p.value)+'</strong><span>'+esc(p.group)+'</span></summary><div class="lit-detail"><p><strong>Status penggunaan:</strong> '+esc(p.usage)+'</p><p>'+esc(p.meaning)+'</p><p>'+esc(p.origin)+'</p>'+paperCard(DATA.literature.papers.find(r=>r.id===p.paper))+'</div></details>').join('')+
  '<h2>Daftar sumber mekanisme dan pemilihan parameter</h2>'+matching('hyper').map(paperCard).join('');
 }
 function evaluation(){
  const eligible=new Set(matching('evaluation').map(p=>p.id)),rows=DATA.literature.metrics.filter(r=>(r.paper==='E48'?status==='all':eligible.has(r.paper))&&[r.variant,r.dataset,r.trait,r.paper].join(' ').toLowerCase().includes(query.toLowerCase()));
  const num=v=>typeof v==='number'?v.toLocaleString('id-ID',{maximumFractionDigits:6}):'Belum diekstrak',columns=metric==='error'?['RMSE','NRMSE']:[metric];
  return '<label class="lit-group">Metrik yang dibaca<select id="lit-metric"><option value="QWK">QWK</option><option value="error">RMSE dan NRMSE</option><option value="Pearson">Pearson</option><option value="AC2">Gwet AC2</option></select></label><p class="reading-info">'+rows.length+' baris · geser tabel di dalam kotak pada layar kecil</p>'+
  '<div class="lit-table-scroll" tabindex="0" aria-label="Tabel evaluasi multi-trait"><table><thead><tr><th>Model</th><th>Data / trait</th>'+columns.map(c=>'<th>'+c+'</th>').join('')+'<th>Bukti & protokol</th></tr></thead><tbody>'+
  rows.map(r=>'<tr><th scope="row">'+esc(r.variant)+'</th><td>'+esc(r.dataset)+'<br><strong>'+esc(r.trait)+'</strong><br>Skala '+esc(r.scale)+'</td>'+columns.map(c=>'<td>'+num(r[c])+'</td>').join('')+'<td><details><summary>Buka uraian</summary><p>'+esc(r.protocol)+'</p><p>'+esc(r.evidence)+'</p><p>'+(r.paper==='E48'?'Hasil proyek':'Indeks prosiding belum terverifikasi')+'</p>'+(r.paper!=='E48'?'<a target="_blank" rel="noopener noreferrer" href="'+esc(DATA.literature.papers.find(p=>p.id===r.paper).url)+'">Sumber paper ↗</a>':'')+'</details></td></tr>').join('')+'</tbody></table></div><h2>Paper multi-trait untuk evaluasi</h2>'+matching('evaluation').map(paperCard).join('')+
  '<p class="reading-info">Tabel error lengkap dari paper inti dengan verifikasi indeks artikel belum tersedia untuk menghitung rata-rata RMSE lintas studi dalam koleksi ini.</p>';
 }
 function standards(){
  const s=DATA.literature;
  return '<section class="card lit-intro"><h2>Standar yang kamu tetapkan</h2><p>'+esc(s.standard)+'</p><p>Jendela pembacaan '+esc(s.checked_on)+' adalah '+esc(s.window)+'.</p><dl class="lit-fields">'+field('Kesesuaian topik','AES multi-trait diperiksa terpisah dari studi holistik, corpus, retrieval atau metode ML umum.')+field('Bukti venue','Kuartil dan kategori dari tahun SJR yang ditautkan. Kuartil dapat berbeda menurut bidang.')+field('Indeks artikel','Pemeriksaan langsung rekam artikel Scopus/SINTA belum tersedia pada koleksi.')+field('Bukti hasil','Catatan PDF, source penulis dan metadata diberi status sesuai sumbernya.')+'</dl><p>'+esc(s.index_source.note)+'</p><p><a target="_blank" rel="noopener noreferrer" href="'+esc(s.index_source.url)+'">Snapshot indeks yang dipakai ↗</a></p></section><section class="card lit-intro"><h2>Cara belajar satu paper</h2><ol><li>Baca masalah, data, trait dan protokolnya.</li><li>Jelaskan hasil dan keterbatasannya.</li><li>Hubungkan batasnya dengan gap penelitianmu.</li><li>Catat perbedaan implementasi dengan E48.</li><li>Tulis varian, tahap, unit, skala dan tabel saat mengutip angka.</li></ol></section>';
 }
 function updateResults(){document.getElementById('lit-results').innerHTML=results();wireResults();}
 function wireResults(){
  const previous=document.getElementById('lit-prev'),next=document.getElementById('lit-next');
  if(previous)previous.onclick=()=>{page--;updateResults();};if(next)next.onclick=()=>{page++;updateResults();};
  const g=document.getElementById('lit-group');if(g){g.value=group;g.onchange=e=>{group=e.target.value;updateResults();};}
  const m=document.getElementById('lit-metric');if(m){m.value=metric;m.onchange=e=>{metric=e.target.value;updateResults();};}
 }
 function wire(){
  document.querySelectorAll('[data-lit-tab]').forEach(b=>b.onclick=()=>{tab=b.dataset.litTab;query='';page=0;group='all';document.getElementById('main').innerHTML=render();wire();});
  const q=document.getElementById('lit-search'),s=document.getElementById('lit-status');
  if(q)q.oninput=e=>{query=e.target.value;page=0;updateResults();};
  if(s){s.value=status;s.onchange=e=>{status=e.target.value;page=0;updateResults();};}
  wireResults();
 }
 return {render,wire};
})();
