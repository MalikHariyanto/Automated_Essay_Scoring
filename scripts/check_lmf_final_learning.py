import json,re,hashlib,base64,zipfile,subprocess, tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
names=['Belajar_Kode_AES_Residual_LMF.html','Belajar_AES_LMF_dan_Sidang.html']
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
    for name in names:
        source=(ROOT/'docs'/name).read_text()
        data=json.loads(re.search(r'<script id="studyData"[^>]*>(.*?)</script>',source,re.S)[1])
        nb=json.loads(base64.b64decode(data['notebookBase64']))
        assert data['studySource']['code_sha256']=='fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98'
        assert len(data['cells'])==14 and len(data['sidang'])==43
        for cell in data['cells']:
            assert cell['source']==''.join(nb['cells'][cell['index']]['source'])
            for note in cell['notes']:assert note['anchor']==cell['source'].split('\n')[note['line']-1].strip()
        for js in re.findall(r'<script>(.*?)</script>',source,re.S):
            with tempfile.NamedTemporaryFile('w',suffix='.js') as f:
                f.write(js);f.flush();subprocess.run(['node','--check',f.name],check=True,capture_output=True)
        context=browser.new_context(offline=True,viewport={'width':1440,'height':1000})
        page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(source,wait_until='load')
        page.locator('#lmfLearningPanel').evaluate('(e)=>e.open=true')
        page.locator('#qaSearch').fill('alpha');assert page.locator('.qa-item:visible').count()>0
        page.locator('#qaSearch').fill('zzzzz');assert page.locator('.qa-item:visible').count()==0
        page.locator('#qaSearch').fill('');page.locator('#qaRandom').click();assert page.locator('.qa-item[open]').count()==1
        page.locator('#lmfLearningPanel').evaluate('(e)=>e.open=false')
        for i in range(14):
            page.evaluate('i=>MLPStudy.openChapter(i)',i)
            page.evaluate("MLPStudy.setTab('code')")
            expect(page.locator('.code-line')).to_have_count(len(data['cells'][i]['htmlLines']))
            expect(page.locator('.margin-note')).to_have_count(len(data['cells'][i]['notes']))
        page.evaluate('MLPStudy.openChapter(5)');page.evaluate("MLPStudy.setTab('code')")
        page.locator('#expandCode').click()
        expect(page.locator('.code-line')).to_have_count(2747)
        expect(page.locator('.margin-note')).to_have_count(180)
        page.keyboard.press('Escape')
        page.evaluate("MLPStudy.setTab('excel')")
        expect(page.locator('#pane-excel')).to_contain_text('0.4411568799')
        for width in [1440,390]:
            page.set_viewport_size({'width':width,'height':1000})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),(name,width)
        assert not errors,errors
        context.close()
    browser.close()
for zname in ['Paket_Belajar_AES_LMF_Final.zip','Paket_Belajar_AES_Empat_Trait.zip']:
    with zipfile.ZipFile(ROOT/'downloads'/zname) as z:
        assert z.testzip() is None and len(z.namelist())==4
        for name in names:assert z.read(name)==(ROOT/'docs'/name).read_bytes()
print('PASS: two offline HTMLs; 14 exact code cells; 180 anchors; full-screen; search/random Q&A; desktop/mobile; result panel; ZIP CRC.')
