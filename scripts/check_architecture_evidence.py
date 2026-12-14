"""Check exact source evidence and offline desktop/mobile navigation."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
import zipfile
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'docs/Bukti_Arsitektur_Kode2.html'
    text=path.read_text()
    data=json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',text,re.S)[1])
    notebook=json.loads(subprocess.check_output(['git','show',data['pin']+':'+data['source']],cwd=ROOT))
    assert len(data['topics'])==25 and len(data['cells'])==14
    for key,cell in data['cells'].items():
        assert cell['lines']==''.join(notebook['cells'][int(key)-1]['source']).splitlines()
    for topic in data['topics']:
        assert topic['proofs']
        for proof in topic['proofs']:
            lines=data['cells'][str(proof['cell'])]['lines']
            assert proof['snippet']=='\n'.join(lines[proof['start']-1:proof['end']])
            assert all(proof['start']<=m<=proof['end'] for m in proof['marks'])
    with zipfile.ZipFile(ROOT/'downloads/embedding/Paket_Bukti_Arsitektur_Kode2.zip') as z:
        assert z.testzip() is None and len(z.namelist())==2
        assert z.read(path.name)==path.read_bytes()
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(ROOT/'docs')))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
            context=b.new_context(viewport={'width':1440,'height':1000})
            p=context.new_page();errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
            p.goto(f'http://127.0.0.1:{server.server_port}/{path.name}')
            context.set_offline(True)
            expect(p.locator('#navigation a')).to_have_count(25)
            expect(p.locator('.source').first).to_contain_text('sections = [')
            for topic in data['topics']:
                p.evaluate('(n)=>location.hash=String(n)',topic['id'])
                expect(p.locator('h1')).to_have_text(topic['title'])
                expect(p.locator('.proof')).to_have_count(len(topic['proofs']))
                p.locator('[data-full="0"]').click()
                expect(p.locator('[data-full="0"]')).to_have_attribute('aria-expanded','true')
                expect(p.locator('.source').first).to_contain_text(data['cells'][str(topic['proofs'][0]['cell'])]['lines'][0])
                p.locator('[data-full="0"]').click()
                for width in [1440,390]:
                    p.set_viewport_size({'width':width,'height':1000})
                    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),(topic['id'],width)
            p.set_viewport_size({'width':1440,'height':1000})
            p.locator('#search').fill('ScalarMix')
            expect(p.locator('#navigation a[href="#7"]')).to_be_visible()
            p.locator('#navigation a[href="#7"]').click()
            expect(p.locator('h1')).to_have_text('ScalarMix per trait')
            p.locator('#search').fill('');p.evaluate('location.hash="1"')
            expect(p.locator('h1')).to_have_text('Penyusunan tiga teks')
            p.screenshot(path='/tmp/aes-code-evidence-desktop.png')
            p.set_viewport_size({'width':390,'height':844});p.screenshot(path='/tmp/aes-code-evidence-mobile.png')
            assert not errors,errors
            b.close()
    finally:
        server.shutdown();server.server_close()
    print('PASS 25 explanations / exact source / 14 cells / full-cell toggle / search / offline / desktop-mobile / ZIP.')

if __name__=='__main__':main()
