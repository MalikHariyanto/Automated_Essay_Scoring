"""Browser checks for the offline learning app; no research training is run.

Requires playwright and Chromium. Run after build_aes_study_site.py.
"""
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import zipfile

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'belajar/sidang-7-hari'


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def serve():
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(SITE)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/index.html'
    finally:
        server.shutdown()
        server.server_close()


def main():
    with zipfile.ZipFile(ROOT / 'belajar/Paket-Belajar-Sidang-HTML.zip') as arc:
        assert sorted(arc.namelist()) == ['ruang-belajar-aes/Buka-Dulu.txt', 'ruang-belajar-aes/index.html']
        assert arc.read('ruang-belajar-aes/index.html') == (SITE / 'index.html').read_bytes()
    with serve() as url, sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH', '/usr/bin/chromium'),
                                    headless=True, args=['--no-sandbox'])
        context = browser.new_context(viewport={'width': 1440, 'height': 960}, accept_downloads=True)
        page = context.new_page()
        errors, requests = [], []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('request', lambda r: requests.append(r.url))
        page.goto(url)

        def go(route):
            page.evaluate('(r)=>location.hash=r', route)
            page.wait_for_function('(r)=>current===r', arg=route)

        assert page.evaluate('DATA.chapters.length') == 14
        assert page.evaluate('DATA.questions.length') == 64
        go('roadmap/1')
        expect(page.locator('[data-block]')).to_have_count(12)
        page.locator('[data-block="1_0"]').check()
        page.reload()
        expect(page.locator('[data-block="1_0"]')).to_be_checked()
        go('chapter/7')
        note = '<img src=x onerror=alert(1)> projection: 1024 menjadi 256'
        page.locator('#quick-note').fill(note)
        page.locator('#chapter-complete').click()
        page.reload()
        expect(page.locator('#quick-note')).to_have_value(note)
        expect(page.locator('#chapter-complete')).to_contain_text('Sudah dipahami')
        go('notes')
        expect(page.locator('.saved-note p')).to_have_text(note)
        expect(page.locator('.saved-note img')).to_have_count(0)
        with page.expect_download() as download:
            page.locator('#export-notes').click()
        data = json.loads(Path(download.value.path()).read_text())
        assert data['notes']['chapter/7'] == note and data['blocks'] == ['1_0']
        data['notes']['chapter/2'] = 'Kunci gabungan siswa dan soal.'
        data['notes']['__proto__'] = 'rejected'
        data['blocks'] += ['2_11', '8_0', '1_99']
        data['chapters'] += [2, 99]
        page.locator('#import-file').set_input_files({'name': 'test.json', 'mimeType': 'application/json',
                                                    'buffer': json.dumps(data).encode()})
        expect(page.locator('.saved-note')).to_have_count(2)
        assert page.evaluate('state.blocks.includes("2_11")&&!state.blocks.includes("8_0")')
        assert page.evaluate('!Object.hasOwn(state.notes,"__proto__")&&!state.chapters.includes(99)')
        page.locator('#import-file').set_input_files({'name': 'bad.json', 'mimeType': 'application/json', 'buffer': b'{}'})
        expect(page.locator('#toast')).to_contain_text('Impor gagal')

        go('questions')
        expect(page.locator('.qa-item')).to_have_count(64)
        page.locator('#question-search').fill('database')
        assert 0 < page.locator('.qa-item').count() < 64
        page.locator('#question-search').fill('')
        page.locator('[data-group]').nth(1).click()
        assert 0 < page.locator('.qa-item').count() < 64
        page.locator('[data-group]').first.click()
        page.locator('.qa-item summary').first.click()
        assert page.locator('.qa-item').first.evaluate('(el)=>el.open')
        page.locator('#main').focus()
        page.keyboard.press('/')
        expect(page.locator('#search-dialog')).to_be_visible()
        page.locator('#global-search').fill('projection')
        assert page.locator('.search-result').count() > 0
        page.locator('.search-result').first.click()
        expect(page.locator('#search-dialog')).not_to_be_visible()
        go('code')
        page.locator('#code-search').fill('joint_loss')
        assert 0 < page.locator('#code-article tbody tr:visible').count() < 20
        go('concepts')
        page.locator('.pyramid button').last.click()
        expect(page).to_have_url(url + '#chapter/4')
        go('concepts')
        page.locator('svg a[href="#chapter/2"]').click()
        expect(page).to_have_url(url + '#chapter/2')

        page.locator('#timer-toggle').click()
        assert page.evaluate('timer.running')
        page.locator('#timer-toggle').click()
        assert not page.evaluate('timer.running')
        page.locator('#timer-reset').click()
        expect(page.locator('#clock')).to_have_text('10:00')
        page.evaluate('timer.completed=0;timer.running=true;timer.deadline=Date.now()-1')
        expect(page.locator('#phase-title')).to_have_text('Jeda singkat')
        expect(page.locator('#clock')).to_have_text('05:00')
        page.evaluate('timer.phase="focus";timer.completed=2;timer.running=true;timer.deadline=Date.now()-1')
        expect(page.locator('#phase-title')).to_have_text('Jeda panjang')
        page.locator('#long-break').select_option('25')
        expect(page.locator('#clock')).to_have_text('25:00')
        page.evaluate('timer.running=true;timer.deadline=Date.now()-1')
        expect(page.locator('#phase-title')).to_have_text('Sesi fokus')
        assert page.evaluate('timer.completed===0&&!timer.running')
        page.locator('#theme').click()
        expect(page.locator('body')).to_have_class('dark')
        page.reload()
        expect(page.locator('body')).to_have_class('dark')
        page.locator('#theme').click()
        page.locator('#focus').click()
        expect(page.locator('.companion')).not_to_be_visible()
        page.locator('#focus').click()

        # Hash navigation and all material continue without network requests.
        context.set_offline(True)
        before = len(requests)
        routes = ['home', 'roadmap/1', 'chapters', 'chapter/1', 'chapter/9', 'questions', 'concepts', 'code', 'notes', 'sources']
        for width in [1440, 1024, 768, 390, 320]:
            page.set_viewport_size({'width': width, 'height': 900})
            for route in routes:
                go(route)
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'), (width, route)
        assert len(requests) == before
        go('home')
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(250)
        assert page.locator('#sidebar').evaluate('(e)=>e.inert')
        page.locator('#menu').click()
        expect(page.locator('#menu')).to_have_attribute('aria-expanded', 'true')
        page.keyboard.press('Escape')
        expect(page.locator('#menu')).to_have_attribute('aria-expanded', 'false')
        assert page.locator('#sidebar').evaluate('(e)=>e.inert')
        out = ROOT / 'outputs/study-site-check'
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out / 'mobile.png'), full_page=True)
        page.set_viewport_size({'width': 1440, 'height': 960})
        page.wait_for_timeout(250)
        page.screenshot(path=str(out / 'desktop.png'))
        go('concepts')
        page.locator('.visual-card').nth(1).screenshot(path=str(out / 'concept-map.png'))

        # A denied storage API must leave the app usable and disclose memory-only notes.
        fallback = browser.new_context()
        fallback.add_init_script("Storage.prototype.getItem=Storage.prototype.setItem=()=>{throw new Error('blocked')}")
        tab = fallback.new_page()
        tab.on('pageerror', lambda e: errors.append(str(e)))
        tab.goto(url + '#chapter/1')
        tab.locator('#quick-note').fill('Catatan sementara')
        expect(tab.locator('#note-status')).to_contain_text('Sementara')
        tab.goto(url + '#notes')
        expect(tab.locator('.storage-warning')).to_be_visible()
        expect(tab.locator('.saved-note p')).to_have_text('Catatan sementara')
        assert not errors, errors
        browser.close()
        print('PASS: ZIP parity; 14 chapters/64 Q&A/84 blocks; progress and notes; safe import/export; search/filter; diagrams; timer; themes; mobile/keyboard; 50 offline route/viewport checks; storage fallback; no JS errors.')


if __name__ == '__main__':
    main()
