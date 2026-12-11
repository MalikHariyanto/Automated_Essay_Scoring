import json,re,zipfile,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from check_aes_study_site import serve
R=Path(__file__).resolve().parents[1]
def main():
    html=(R/'belajar/sidang-7-hari/index.html').read_text()
    d=json.loads(re.search(r'<script id="study-data"[^>]*>(.*?)</script>',html,re.S)[1])
    assert len(d['chapters'])==14 and len(d['questions'])==81
    assert d['chapters'][2]['title']=='Rubrik AES: mengapa empat skor?'
    assert all('Sistem Informasi' not in q['question'] for q in d['questions'])
    assert 'primary key' not in json.dumps(d['chapters'],ensure_ascii=False).lower()
    assert 'dua pertanyaan penelitian' in json.dumps(d['chapters'][0],ensure_ascii=False).lower()
    assert sum(len(c['lesson']['concepts']) for c in d['chapters'])==42
    for f in ['templates/aes_study/style.css','templates/aes_study/index.html']:
        assert (R/f).read_bytes()==subprocess.check_output(['git','show','86450878517f3a3bb418915094bfa60b19133830:'+f],cwd=R)
    with serve() as url,sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        context=b.new_context(viewport={'width':1440,'height':1000},reduced_motion='reduce');p=context.new_page();errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
        p.goto(url);context.set_offline(True)
        for i in range(1,15):
            p.evaluate('n=>location.hash="chapter/"+n',i);p.wait_for_function('n=>current==="chapter/"+n',arg=i)
            expect(p.locator('.concept-leaf')).to_have_count(3)
            for j in range(3):p.locator('[data-lesson-concept]').nth(j).click();expect(p.locator('#concept-explain')).to_contain_text('LMF final')
            for j in range(4):p.locator('[data-lesson-step]').nth(j).click()
            assert p.locator('.theory-unit').count()>3
            if i==7:expect(p.locator('.architecture-map')).to_contain_text('LMF rank4')
            if i==3:
                expect(p.locator('.database-map')).to_contain_text('Satu jawaban, empat aspek')
                assert 'Foreign key' not in p.locator('#main').inner_text()
            if i==9:
                p.locator('#range-trait').select_option('4');p.locator('#raw-rmse').fill('0.6');expect(p.locator('#relative-value')).to_have_text('0,15')
            for w in [1440,390]:
                p.set_viewport_size({'width':w,'height':1000});assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),(i,w)
        p.set_viewport_size({'width':1440,'height':1000})
        p.evaluate('location.hash="questions"');expect(p.locator('.qa-item')).to_have_count(81)
        p.locator('#question-search').fill('Sistem Informasi');expect(p.locator('#question-count')).to_have_text('0 pertanyaan · klik untuk membuka contoh jawaban')
        p.locator('#question-search').fill('rumusan');expect(p.locator('#question-count')).not_to_have_text('0 pertanyaan · klik untuk membuka contoh jawaban')
        p.locator('#question-search').fill('');p.locator('.qa-item summary').first.click();expect(p.locator('.qa-answer').first).to_be_visible()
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
    print('PASS Ruang Belajar AES: unchanged layout/CSS;14chapters/42contexts/81questions;rubric replaces DB;two thesis research questions;concepts/steps/lab;offline;notes/timer/theme;desktop/mobile;literature;ZIP')
if __name__=='__main__':main()
