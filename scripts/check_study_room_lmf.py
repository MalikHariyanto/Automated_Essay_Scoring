import json,re,zipfile,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from check_aes_study_site import serve
from study_theory_units import source_index
from study_question_examples import TRAINING,TENSOR,PARAMETERS,NORMALIZATION
R=Path(__file__).resolve().parents[1]
def main():
    html=(R/'belajar/sidang-7-hari/index.html').read_text()
    d=json.loads(re.search(r'<script id="study-data"[^>]*>(.*?)</script>',html,re.S)[1])
    assert len(d['chapters'])==14 and len(d['questions'])==81
    assert d['chapters'][2]['title']=='Rubrik AES: mengapa empat skor?'
    assert all('Sistem Informasi' not in q['question'] for q in d['questions'])
    assert 'primary key' not in json.dumps(d['chapters'],ensure_ascii=False).lower()
    assert 'dua pertanyaan penelitian' in json.dumps(d['chapters'][0],ensure_ascii=False).lower()
    index=source_index();codes=0
    for chapter in d['chapters']:
        assert len(chapter['units'])==3
        for unit in chapter['units']:
            assert not unit['title'].endswith('…')
            assert len(re.sub(r'<[^>]*>','',unit['html']))>400
            for label in ['Definisi dan peran','Mekanisme / cara menafsirkan','Contoh atau bukti angka','Lokasi naskah dan batas bukti']:assert label in unit['html']
            assert unit['evidence']
            for proof in unit['evidence']:
                if proof['kind']=='code':
                    cell,lines,node=index[proof['function']]
                    assert proof['cell']==cell and proof['start']==node.lineno
                    assert proof['snippet']=='\n'.join(lines[proof['start']-1:proof['end']]);codes+=1
    assert codes==35
    assert sum(bool(q['example_key']) for q in d['questions'])==49
    import ast,io,contextlib
    for lesson,expected in [(TRAINING,['1.336','0.440896']),(TENSOR,['2 3']),(PARAMETERS,['262400']),(NORMALIZATION,['[0.75, 1.0, 0.5, 1.0]','0.004375'])]:
        snippet=re.search(r'```python\n(.*?)\n```',lesson,re.S)[1]
        ast.parse(snippet);out=io.StringIO()
        with contextlib.redirect_stdout(out):exec(compile(snippet,'authored learning example','exec'),{})
        for text in expected:assert text in out.getvalue()
    assert sum(len(c['lesson']['concepts']) for c in d['chapters'])==42
    for f in ['templates/aes_study/style.css','templates/aes_study/index.html']:
        assert (R/f).read_bytes()==subprocess.check_output(['git','show','86450878517f3a3bb418915094bfa60b19133830:'+f],cwd=R)
    with serve() as url,sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        context=b.new_context(viewport={'width':1440,'height':1000},reduced_motion='reduce');p=context.new_page();errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
        p.goto(url);context.set_offline(True)
        p.locator('#navigation a[href="#fundamentals"]').click()
        expect(p.locator('#fund-panel')).to_contain_text('Kenapa aplikasi hanya menggunakan S3?')
        expect(p.locator('.fund-followup')).to_have_count(7)
        for item in p.locator('.fund-followup').all():
            item.locator('summary').click()
            expect(item.locator('.fund-proof')).to_be_visible()
            expect(item.locator('.fund-note')).to_be_visible()
        p.locator('#fund-tab-evidence').click()
        expect(p.locator('#fund-panel')).to_contain_text('0.441157')
        expect(p.locator('#fund-panel')).to_contain_text('0.00084441')
        for width in [1440,390]:
            p.set_viewport_size({'width':width,'height':1000})
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),('fundamentals evidence',width)
        p.locator('#fund-tab-evidence').focus();p.keyboard.press('ArrowRight')
        expect(p.locator('#fund-tab-notes')).to_have_attribute('aria-selected','true')
        expect(p.locator('#fund-panel')).to_contain_text('Model usulan')
        p.keyboard.press('Home')
        expect(p.locator('#fund-tab-answer')).to_have_attribute('aria-selected','true')
        for width in [1440,390]:
            p.set_viewport_size({'width':width,'height':1000})
            p.locator('.fund-followup summary').first.click()
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),('fundamentals answer',width)
        p.set_viewport_size({'width':1440,'height':1000})
        p.locator('#quick-note').fill('Alasan S3 mengikuti rumusan masalah kedua')
        context.set_offline(False);p.reload();context.set_offline(True)
        expect(p.locator('#quick-note')).to_have_value('Alasan S3 mengikuti rumusan masalah kedua')
        p.screenshot(path='/tmp/aes-fundamentals-desktop.png')
        for i in range(1,15):
            p.evaluate('n=>location.hash="chapter/"+n',i);p.wait_for_function('n=>current==="chapter/"+n',arg=i)
            expect(p.locator('.concept-leaf')).to_have_count(3)
            for j in range(3):p.locator('[data-lesson-concept]').nth(j).click();expect(p.locator('#concept-explain')).to_contain_text('LMF final')
            for j in range(4):p.locator('[data-lesson-step]').nth(j).click()
            expect(p.locator('.theory-surface .theory-unit')).to_have_count(3)
            for j in range(3):
                unit=p.locator('.theory-surface .theory-unit').nth(j)
                unit.locator('summary').click()
                expect(unit.locator('.article')).to_contain_text('Lokasi naskah dan batas bukti')
                unit.locator('summary').click()
            if i==7:expect(p.locator('.architecture-map')).to_contain_text('LMF rank4')
            if i==3:
                expect(p.locator('.database-map')).to_contain_text('Satu jawaban, empat aspek')
                assert 'Foreign key' not in p.locator('#main').inner_text()
            if i==9:
                p.locator('#range-trait').select_option('4');p.locator('#raw-rmse').fill('0.6');expect(p.locator('#relative-value')).to_have_text('0,15')
            for w in [1440,390]:
                p.set_viewport_size({'width':w,'height':1000})
                p.locator('.theory-surface .theory-unit').nth(1).evaluate('(e)=>e.open=true')
                assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),(i,w)
                p.locator('.theory-surface .theory-unit').nth(1).evaluate('(e)=>e.open=false')
        p.set_viewport_size({'width':1440,'height':1000})
        p.evaluate('location.hash="questions"');expect(p.locator('.qa-item')).to_have_count(81)
        p.locator('#question-search').fill('Sistem Informasi');expect(p.locator('#question-count')).to_have_text('0 pertanyaan · klik untuk membuka contoh jawaban')
        p.locator('#question-search').fill('rumusan');expect(p.locator('#question-count')).not_to_have_text('0 pertanyaan · klik untuk membuka contoh jawaban')
        p.locator('#question-search').fill('');p.locator('.qa-item summary').first.click();expect(p.locator('.qa-answer').first).to_be_visible()
        for qid,needle in [(5,'1024'),(7,'1.336'),(9,'N = len(x)')]:
            p.locator('.qa-item').evaluate_all('(rows)=>rows.forEach(r=>r.open=false)')
            unit=p.locator('#q-'+str(qid));unit.locator('summary').click()
            expect(unit).to_contain_text(needle)
            assert unit.locator('pre').count()>0
            for width in [1440,390]:
                p.set_viewport_size({'width':width,'height':1000});assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),(qid,width)
        p.set_viewport_size({'width':1440,'height':1000})
        p.locator('#quick-note').fill('Catatan uji LMF');p.wait_for_timeout(600)
        p.locator('#timer-toggle').click();expect(p.locator('#timer-toggle')).to_contain_text('Jeda')
        p.locator('#theme').click();context.set_offline(False);p.reload();context.set_offline(True);expect(p.locator('#quick-note')).to_have_value('Catatan uji LMF')
        p.evaluate('location.hash="chapter/7"');expect(p.locator('.architecture-map')).to_be_visible();p.screenshot(path='/tmp/ruang-belajar-lmf-desktop.png')
        p.set_viewport_size({'width':390,'height':844});p.screenshot(path='/tmp/ruang-belajar-lmf-mobile.png')
        p.evaluate('location.hash="literature"');p.wait_for_timeout(100)
        for tab in ['hyper','evaluation','standards']:p.locator('[data-lit-tab="'+tab+'"]').click()
        assert not errors,errors;b.close()
    with zipfile.ZipFile(R/'belajar/Paket-Belajar-Sidang-HTML.zip') as z:
        assert z.testzip() is None and z.read('ruang-belajar-aes/index.html')==html.encode()
        assert len(z.namelist())==4
        assert z.read('ruang-belajar-aes/Bukti_Agregat_LMF.json')==(R/'docs/snapshots/lmf_learning_evidence.json').read_bytes()
        import csv,io
        rows=list(csv.DictReader(io.StringIO(z.read('ruang-belajar-aes/Bukti_Metrik_Uji_LMF.csv').decode('utf-8-sig'))))
        evidence=json.loads(z.read('ruang-belajar-aes/Bukti_Agregat_LMF.json'))
        for r in rows:assert float(r['QWK'])==evidence['scenarios'][r['Skenario']]['macro']['QWK']
        for s in evidence['scenarios'].values():
            for t in s['traits']:
                assert sum(t['teacher_counts'])==sum(t['prediction_counts'])==s['n']
                assert sum(sum(row) for row in t['confusion'])==s['n']
                assert sum(row[i] for i,row in enumerate(t['confusion']))==t['exact_count']
    print('PASS Ruang Belajar AES: unchanged layout/CSS;14chapters/42contexts/81questions;rubric replaces DB;two thesis research questions;concepts/steps/lab;offline;notes/timer/theme;desktop/mobile;literature;ZIP')
if __name__=='__main__':main()
