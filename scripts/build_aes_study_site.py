"""Build a self-contained offline HTML study companion from the reviewed Markdown."""
from pathlib import Path
import hashlib, html, json, re, zipfile
import markdown

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'belajar/sidang-7-hari'
TEMPLATE=ROOT/'templates/aes_study'
LINKS={'01-Jadwal-dan-Cara-Belajar.md':'#roadmap/1','02-Materi-Inti.md':'#chapter/1',
       '03-Bank-Pertanyaan.md':'#questions','04-Peta-Kode-E50.md':'#code','05-Sumber-dan-Batas.md':'#sources','README.md':'#home'}

def render(source):
    source=re.sub(r'```mermaid[\s\S]*?```','',source)
    source=re.sub(r'(?m)([^\n])\n(?=(?:\d+\.|[-*]) )',r'\1\n\n',source)
    out=markdown.markdown(source,extensions=['tables','fenced_code','sane_lists'])
    for name,target in LINKS.items():out=out.replace('href="'+name+'"','href="'+target+'"')
    out=re.sub(r'<a href="(https?://[^\"]+)"',r'<a target="_blank" rel="noopener noreferrer" href="\1"',out)
    return re.sub(r'(<table>[\s\S]*?</table>)',r'<div class="table-scroll" tabindex="0">\1</div>',out)

def build():
    texts={p.name:p.read_text() for p in SOURCE.glob('*.md')}
    matches=list(re.finditer(r'^## Bab\s*(\d+)\s*[—–-]\s*(.+)$',texts['02-Materi-Inti.md'],re.M))
    visual=json.loads((TEMPLATE/'visual-lessons.json').read_text())
    chapters=[]
    for i,m in enumerate(matches):
        body=texts['02-Materi-Inti.md'][m.end():matches[i+1].start() if i+1<len(matches) else None].strip()
        units=[]
        for paragraph in re.split(r'\n\s*\n',body):
            if not paragraph.strip():continue
            plain=re.sub(r'[#*`|]','',paragraph).strip()
            title=re.split(r'(?<=[.!?])\s|\n',plain)[0]
            if len(title)>100:title=title[:97].rsplit(' ',1)[0]+'…'
            units.append({'title':title,'html':render(paragraph)})
        lesson=visual[int(m[1])-1]
        chapters.append({'id':int(m[1]),'title':m[2],'html':render(body),'text':body+' '+json.dumps(lesson,ensure_ascii=False),'lesson':lesson,'units':units})
    schedule=texts['01-Jadwal-dan-Cara-Belajar.md'];matches=list(re.finditer(r'^## Hari (\d+)\s*[—–-]\s*(.+)$',schedule,re.M))
    days=[]
    for i,m in enumerate(matches):
        end=matches[i+1].start() if i+1<len(matches) else schedule.index('## 11–13 Desember')
        body=schedule[m.end():end].strip();blocks=[]
        for line in body.splitlines():
            if re.match(r'^\|\s*[1-4]\s*\|',line):
                cols=[x.strip() for x in line.strip('|').split('|')]
                blocks.extend(cols[1:4])
        assert len(blocks)==12
        days.append({'id':int(m[1]),'title':m[2].split(':',1)[-1].strip(),'date':f'{int(m[1])+3} Desember',
                     'html':render(body),'blocks':blocks})
    questions=[];group=''
    for line in texts['03-Bank-Pertanyaan.md'].splitlines():
        if line.startswith('## '):group=line[3:]
        m=re.match(r'^(\d+)\. \*\*(.*?)\*\*\s*(.*)',line)
        if m:questions.append({'id':int(m[1]),'question':m[2],'answer':render(m[3]),'text':m[3],'group':group})
    assert len(chapters)==14 and len(days)==7 and len(questions)>=43
    payload={'chapters':chapters,'days':days,'questions':questions,
             'code':render(texts['04-Peta-Kode-E50.md']), 'sources':render(texts['05-Sumber-dan-Batas.md']),
             'afterweek':render(schedule[schedule.index('## 11–13 Desember'):]),
             'literature':json.loads((TEMPLATE/'literature.json').read_text()),
             'files':{name:hashlib.sha256(text.encode()).hexdigest() for name,text in texts.items()}}
    data=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    output=(TEMPLATE/'index.html').read_text().replace('__CSS__',(TEMPLATE/'style.css').read_text()).replace('__JS__',(TEMPLATE/'literature.js').read_text()+'\n'+(TEMPLATE/'lessons.js').read_text()+'\n'+(TEMPLATE/'app.js').read_text()).replace('__DATA__',data)
    (SOURCE/'index.html').write_text(output)
    readme='Ruang Belajar AES — offline\n\nEkstrak ZIP, lalu buka index.html di browser. Tidak perlu server atau internet untuk materi/diagram.\nProgres dan catatan tersimpan di browser/perangkat bila penyimpanan tersedia. Gunakan Ekspor catatan untuk backup.\nInstagram/YouTube yang diminta belum dapat diakses (403); atribusi sumber dijelaskan di halaman Sumber.\nIni bahan belajar, bukan model penskoran atau jaminan kelulusan.\n'
    (SOURCE/'Buka-Dulu.txt').write_text(readme)
    z=ROOT/'belajar/Paket-Belajar-Sidang-HTML.zip'
    with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED) as arc:
        arc.writestr('ruang-belajar-aes/index.html',output)
        arc.writestr('ruang-belajar-aes/Buka-Dulu.txt',readme)
    print('Built offline HTML:',len(output.encode()),'bytes;14chapters/7days;',len(questions),'questions')

if __name__=='__main__':build()
