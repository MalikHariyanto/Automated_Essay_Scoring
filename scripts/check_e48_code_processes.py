"""Check process navigation against exact notebook line coverage, offline."""
from pathlib import Path
import json,threading,zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass

def check():
 server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT)));threading.Thread(target=server.serve_forever,daemon=True).start()
 try:
  with sync_playwright() as pw:
   browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
   context=browser.new_context(viewport={'width':1440,'height':1000},reduced_motion='reduce');page=context.new_page();page.set_default_timeout(7000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto('http://127.0.0.1:'+str(server.server_port)+'/docs/Belajar_Kode_E48_MultiTrait.html');context.set_offline(True)
   data=page.evaluate('MLPStudy.data');assert len(data['processes'])==18
   expected=[[c['index'],line] for c in data['cells'] for line in range(1,len(c['htmlLines'])+1)]
   page.evaluate("MLPStudy.setTab('code')");page.locator('#expandCode').click()
   expect(page.locator('.e48-process-section')).to_have_count(18)
   actual=page.locator('.code-line').evaluate_all('(rows)=>rows.map(r=>[Number(r.dataset.cell),Number(r.dataset.line)])');assert actual==expected
   expect(page.locator('.margin-note')).to_have_count(121)
   for process in data['processes']:
    page.locator('#e48ProcessSelect').select_option(process['id'])
    expect(page.locator('.e48-process-section.is-reading')).to_have_attribute('id',process['id'])
    expect(page.locator('#e48ProcessLocation')).to_contain_text('Proses '+str(process['number'])+'/18')
    assert page.locator('#'+process['id']+'-title').is_visible()
   expect(page.locator('#e48ProcessNext')).to_be_disabled();page.locator('#e48ProcessPrev').click();expect(page.locator('#e48ProcessSelect')).to_have_value('process-17')
   page.locator('#e48ProcessSelect').select_option('process-1');expect(page.locator('#e48ProcessPrev')).to_be_disabled();page.locator('#e48ProcessNext').click();expect(page.locator('#e48ProcessSelect')).to_have_value('process-2')
   # Manual scrolling and note navigation update the breadcrumb, not just the selector.
   page.evaluate("const r=document.querySelector('#codeScroll'),t=document.querySelector('#process-10');r.scrollTop+=t.getBoundingClientRect().top-r.getBoundingClientRect().top+150")
   expect(page.locator('#e48ProcessSelect')).to_have_value('process-10')
   page.locator('#codeTools > summary').click();page.locator('#codeFind').fill('class ScalarMix')
   expect(page.locator('#e48ProcessSelect')).to_have_value('process-5');page.locator('#codeFind').fill('');page.locator('#codeTools > summary').click()
   shots=ROOT/'outputs/e48-process-check';shots.mkdir(parents=True,exist_ok=True)
   for width in [1440,1024,768,390,320]:
    page.set_viewport_size({'width':width,'height':1000});page.locator('#e48ProcessSelect').select_option('process-5')
    expect(page.locator('#e48ProcessSelect')).to_have_value('process-5')
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
    box=page.locator('#e48ProcessNav').bounding_box();scroll=page.locator('#codeScroll').bounding_box();assert box['y']+box['height']<=scroll['y']+1
    assert page.locator('#codeScroll').evaluate('(e)=>e.scrollHeight>e.clientHeight')
    if width in [1440,390]:page.screenshot(path=str(shots/('process-'+str(width)+'.png')))
   page.set_viewport_size({'width':1440,'height':1000});page.locator('#codeTools > summary').click();page.locator('#marginNotesToggle').click();expect(page.locator('.e48-process-section')).to_have_count(18)
   assert page.locator('.code-line').evaluate_all('(rows)=>rows.map(r=>[Number(r.dataset.cell),Number(r.dataset.line)])')==expected
   page.locator('#codeTools > summary').click();page.locator('#e48ProcessSelect').select_option('process-6');expect(page.locator('.e48-process-section.is-reading')).to_have_attribute('id','process-6')
   page.locator('#canvasModeToggle').click();expect(page.locator('#e48ProcessNav')).to_have_count(0);expect(page.locator('.e48-process-section')).to_have_count(0)
   page.locator('#canvasModeToggle').click();expect(page.locator('#e48ProcessNav')).to_have_count(1)
   page.keyboard.press('Escape');expect(page.locator('#codeDialog')).not_to_be_visible();expect(page.locator('#e48ProcessNav')).to_have_count(0)
   page.locator('#expandCode').click();expect(page.locator('.e48-process-section')).to_have_count(18)
   page.locator('#closeCode').click();assert not errors,errors
   browser.close()
 finally:server.shutdown();server.server_close()
 print('PASS: 18 ordered process sections; all 2,210 source lines once; 121 notes; jump/prev/next/manual-scroll/find; two note modes; fullscreen re-entry; offline; five viewports; no JS errors.')
if __name__=='__main__':check()
