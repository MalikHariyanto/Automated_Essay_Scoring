"""Build standalone E48 code book using the original three-input study reader."""
import ast, base64, hashlib, html, json, re
from pathlib import Path
from build_mlp_study import highlighted_lines
from e48_code_notes import ROLES, PURPOSE, IMPORTANT, DETAILS
from e48_code_processes import process_sections
ROOT=Path(__file__).resolve().parents[1]
SOURCE='notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb'
PIN='bf29723a6da5ab00ee81944a20b1331023599919'
URL='https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/'+PIN+'/'+SOURCE

def build():
    raw=(ROOT/SOURCE).read_bytes();nb=json.loads(raw);cells=[];chapters=[]
    for index,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code':continue
        src=''.join(cell['source']);lines=src.split('\n');role=cell['metadata']['aes_multitrait_role'];title,goal=ROLES[role];notes=[]
        def add(line,title,body,kind='definition',details=None):
            if any(n['line']==line for n in notes):return
            notes.append(dict(id='e48-'+str(index)+'-'+str(line),line=line,title=title,body=body,kind=kind,anchor=lines[line-1].strip(),details=details or []))
        clean='\n'.join('pass' if s.startswith(('!','%')) else s for s in lines)
        try:tree=ast.parse(clean)
        except SyntaxError:tree=ast.Module(body=[],type_ignores=[])
        def walk(items,parent=''):
            for n in items:
                if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):continue
                name=(parent+'.' if parent else '')+n.name;purpose=PURPOSE.get(name,PURPOSE.get(n.name))
                if not purpose:raise ValueError('Missing curated explanation: '+name)
                isclass=isinstance(n,ast.ClassDef)
                args=[] if isclass else [a.arg for a in n.args.posonlyargs+n.args.args+n.args.kwonlyargs]
                returns=[] if isclass else [ast.get_source_segment(clean,r.value) for r in ast.walk(n) if isinstance(r,ast.Return) and r.value]
                details=[['Posisi dalam E48',goal],['Cara membaca',('class mendefinisikan tipe objek; __init__ menyiapkan atribut, forward dipanggil oleh PyTorch.' if isclass else 'Input formal: '+(', '.join(args) or 'tanpa argumen eksplisit')+'. self menunjuk objek yang sedang digunakan.' )]]
                if returns:details.append(['Keluaran pada source','; '.join(dict.fromkeys(returns))[:900]+'. Telusuri nama tersebut pada baris return dan pemanggilnya.'])
                doc=ast.get_docstring(n)
                if doc:details.append(['Catatan penulis source',doc])
                add(n.lineno,name,purpose,details=DETAILS.get(name,[])+details)
                if isclass:walk(n.body,name)
        walk(tree.body)
        for anchor,label,body in IMPORTANT:
            for line,text in enumerate(lines,1):
                if anchor in text:add(line,label,body,'fundamental')
        if not notes:add(next((i for i,l in enumerate(lines,1) if l.strip() and not l.startswith('#')),1),title,goal,'fundamental')
        notes.sort(key=lambda n:n['line'])
        c=dict(index=index,ordinal=len(cells)+1,title=title,role=role,source=src,htmlLines=highlighted_lines(src),notes=notes,sha256=hashlib.sha256(src.encode()).hexdigest())
        cells.append(c);chapters.append(dict(title=title,goal=goal,cells=[index],terms=[],flow=['Baca tujuan blok','Ikuti input → proses → keluaran','Telusuri fungsi/baris dan catatan'],read=[goal,'Source E48 dipertahankan utuh. Resep hasil terpilih adalah E48_00_control; keberadaan kontrol dan tujuh trial TPE menjelaskan proses pencarian E48 asli, bukan rekomendasi menjalankan beberapa S3 pada eksperimen berikutnya.'] if role=='e48_search' else [goal,'Buka Kode + sticky note. Catatan sejajar menjelaskan peran fungsi, argumen dan keluaran; salin anchor untuk menemukannya kembali di Colab.']))
    literature=json.loads((ROOT/'templates/aes_study/literature.json').read_text())
    data=dict(processes=process_sections(cells),cells=cells,chapters=chapters,glossary={},markdown=[],learningLayout='margin',screenshotMappings=[],studySnapshot={'native':{},'books':[]},snapshot={},studySource=dict(experiment='E48',commit=PIN,path=SOURCE,notebook_sha256=hashlib.sha256(raw).hexdigest()),coverage=dict(annotations=sum(len(c['notes']) for c in cells),code_lines=sum(len(c['htmlLines']) for c in cells)),hyperparameters=literature['hyperparameters'],metrics=[m for m in literature['metrics'] if m['paper']=='E48'])
    t=(ROOT/'scripts/templates/mlp_study.html').read_text()
    t=re.sub(r'<nav class="workspace-switch"[\s\S]*?(?=<section id="reader")','',t)
    t=t.replace('E6','E48').replace('EKSPERIMEN 6','EKSPERIMEN 48').replace('eksperimen 6','eksperimen 48').replace('Eksperimen 6','Eksperimen 48')
    t=re.sub(r'https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/[^" ]+\.ipynb',URL,t)
    t=t.replace('Dari satu esai.<br>Jadi <em>satu skor.</em>','Tiga teks masuk.<br>Empat <em>aspek dinilai.</em>')
    t=re.sub(r'<p class="lead">.*?</p>','<p class="lead">Bongkar S3 E48 dari input, encoder, fusion, empat trait dan subtotal sampai evaluasi. Source utuh, catatan per fungsi dan baris, satu meja belajar.</p>',t)
    t=re.sub(r'<div class="scenario-tags">.*?</div>','<div class="scenario-tags"><span>S3 · RoBERTa + BGE-M3</span><span>Empat trait + subtotal</span><span>Resep terpilih · E48_00_control</span></div>',t)
    t=re.sub(r'<p class="source-caption">.*?</p>','<p class="source-caption">Source E48 dipin '+PIN[:7]+'. Ringkasan hasil dari arsip publik E48. Buku ini tidak menjalankan training.</p>',t)
    t=t.replace('Ringkasan semua eksperimen →','Konfigurasi & hasil E48 →').replace('300</b>','2.688</b>').replace('jawaban · satu skor guru','jawaban valid · empat trait').replace('240 / 60','2.148 / 540').replace('30</b>','22</b>').replace('__EXPERIMENT_COUNT__ eksperimen','1 resep terpilih').replace('hasil tersimpan yang dibandingkan','E48_00_control').replace('semua 30 blok','semua 22 blok')
    t=t.replace('04 · Hasil Excel','04 · Konfigurasi & hasil').replace('S3 boleh unggul di CV dan kalah dari S1 di test. Baca empat metrik bersama, pisahkan pemilihan model dari evaluasi akhir, dan jangan menganggap jumlah layer sebagai jaminan hasil.','Pemilihan E48 memakai minimum RMSE ternormalisasi lima output pada OOF. QWK empat trait tetap dilaporkan terpisah. Hasil satu run tidak membuktikan keunggulan atas S1/S2 atau menghilangkan subjektivitas guru.')
    t=t.replace('E48 / LR S3 5e-6','E48 / MULTI-TRAIT').replace('File pribadi diproses lokal','Agregat publik · tanpa data siswa')
    css='\n'.join((ROOT/'scripts/templates'/p).read_text() for p in ['mlp_study.css','mlp_excel.css','mlp_scroll.css','mlp_compare_fullscreen.css','mlp_ui_refinement.css','mlp_e6_refresh.css','e21_study.css','three_input_learning.css'])
    for name,marker in [('paper_splash.svg','__SPLASH__'),('paper_city.svg','__CITY__')]:css=css.replace(marker,'data:image/svg+xml;base64,'+base64.b64encode((ROOT/'scripts/assets'/name).read_bytes()).decode())
    css+='\n.e48-evidence{overflow:auto;max-height:55vh}.e48-evidence table{border-collapse:collapse;min-width:600px;width:100%}.e48-evidence td,.e48-evidence th{padding:12px;border-bottom:1px solid #b9c8d2;text-align:left;vertical-align:top}.e48-evidence th{position:sticky;top:0;background:#f4f6ef}.margin-note details{font-size:13px;line-height:1.7;margin-top:12px}.margin-note details p{overflow-wrap:anywhere}.margin-note summary{cursor:pointer;font-weight:bold}.margin-note{max-width:100%}'
    script=(ROOT/'scripts/templates/mlp_study.js').read_text()
    a=script.index('function renderGuide(){');b=script.index('function modelDiagram(){',a)
    script=script[:a]+"function renderGuide(){const c=D.chapters[state.chapter],root=$('guideContent');root.replaceChildren(node('p',c.goal,'chapter-summary'),readingCards(c));const b=node('button','Buka kode & sticky note →','btn primary');b.onclick=()=>setTab('code');root.append(b,node('p','Hanya E48. Model dan hyperparameter efektif: E48_00_control. Source tidak diubah; catatan dibuat terpisah dari kode.','privacy-note'));}\n"+script[b:]
    a=script.index('function renderOutputs(){');b=script.index('function historyChart(){',a)
    script=script[:a]+"function renderOutputs(){$('outputContent').replaceChildren(node('h3','Status output source'),node('p','Notebook publik E48 tidak menyertakan log eksekusi. Angka hasil pada tab Konfigurasi & hasil berasal dari arsip hasil E48, bukan output yang direka untuk setiap cell.'),readingCards(D.chapters[state.chapter]));}\n"+script[b:]
    script=script.replace('return BLOCK_TITLES[c.index]||c.title','return c.title')
    margin=(ROOT/'scripts/templates/three_input_learning.js').read_text()
    margin=margin.replace('toolbar.append(toggle,mapping)','toolbar.append(toggle)')
    margin=margin.replace("card.append(anchor,copy);return card;","card.append(anchor,copy);for(const [heading,body] of n.details||[]){const detail=node('details');detail.append(node('summary',heading),node('p',body));card.append(detail)}return card;")
    script=script.replace('/*__THREE_INPUT_NOTES__*/',margin)
    custom="""
function renderExcel(){const root=$('pane-excel');root.replaceChildren(node('h3','Resep terpilih · E48_00_control'),node('p','Nilai konfigurasi berasal dari candidate_configurations pada arsip E48. Kolom penggunaan membedakan key aktif, konstanta literal dan metadata yang tidak mengatur jalur S3. Minimum objective OOF lima output: 0,2282247543. Refit final 4 epoch. Macro QWK test empat trait: 0,4345548069.'));
function table(headers,rows){const box=node('div',undefined,'e48-evidence'),t=node('table'),head=node('thead'),r=node('tr'),body=node('tbody');box.tabIndex=0;for(const h of headers)r.append(node('th',h));head.append(r);t.append(head);for(const row of rows){const tr=node('tr');for(const v of row)tr.append(node('td',typeof v==='object'?JSON.stringify(v):String(v)));body.append(tr)}t.append(body);box.append(t);return box}
root.append(table(['Kelompok','Parameter','Nilai arsip','Penggunaan pada source'],D.hyperparameters.map(h=>[h.group,h.key,h.value,h.usage+' · '+h.meaning])),node('h3','Empat trait · test 540 jawaban'),table(['Trait','Skala','RMSE','NRMSE','Pearson','QWK','Gwet AC2'],D.metrics.map(m=>[m.trait,m.scale,m.RMSE,m.NRMSE,m.Pearson,m.QWK,m.AC2])),node('p','NRMSE = RMSE / (maksimum − minimum) per trait: Isi dibagi 3, tiga trait lainnya dibagi 1. RMSE memakai skor kontinu; QWK/AC2 memakai kategori. AC2 bukan persentase prediksi tepat.'));
const a=node('a','Buka arsip bukti E48 ↗');a.href='https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/bf29723a6da5ab00ee81944a20b1331023599919/eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json';a.target='_blank';a.rel='noopener';root.append(a);}
"""
    script=script.replace('/*__EXCEL_EXPLORER__*/',custom)
    script=script.replace("$('pinCount').textContent", "$('heroDashboard').onclick=()=>{setTab('excel');$('reader').scrollIntoView()};$('startBook').onclick=()=>$('reader').scrollIntoView();$('pinCount').textContent")
    script=script.replace('30 blok','22 blok').replace('/30','/22').replace(' / 30',' / 22')
    script=script.replace("if(n.term)note.append","for(const [heading,body] of n.details||[]){const detail=node('details');detail.append(node('summary',heading),node('p',body));note.append(detail)}if(n.term)note.append")
    script=script.replace("$('pinCount').textContent=D.coverage.annotations;setMotion();openChapter(0);",(ROOT/'scripts/templates/e48_code_processes.js').read_text()+"\n$('pinCount').textContent=D.coverage.annotations;setMotion();openChapter(0);")
    css+='\n'+(ROOT/'scripts/templates/e48_code_processes.css').read_text()
    script+='\n'+(ROOT/'scripts/templates/mlp_scroll_boundary.js').read_text()
    out=t.replace('__STYLE__',css).replace('__SYMBOLS__',(ROOT/'scripts/assets/paper_spider_symbols.svg').read_text()).replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/')).replace('__PRIVATE_PAYLOAD__','').replace('__VENDOR__','').replace('__SCRIPT__',script)
    for dest in ['docs/Belajar_Kode_E48_MultiTrait.html','downloads/Belajar_Kode_E48_MultiTrait.html']:(ROOT/dest).write_text(out)
    print(len(cells),'blocks;',data['coverage'],len(out.encode()),'bytes')
if __name__=='__main__':build()
