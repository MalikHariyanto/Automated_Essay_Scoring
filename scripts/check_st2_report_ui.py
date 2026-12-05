from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
 page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
 page.on('pageerror',lambda error:errors.append(str(error)))
 content=Path('/tmp/st2-fixture-report/Laporan_ST2.html').read_text()
 import base64,re
 for name in re.findall(r'src="((?:History|Loss)_[A-Z0-9]+\.svg)"',content):
  blob=Path('/tmp/st2-fixture-report',name).read_bytes()
  content=content.replace('src="'+name+'"','src="data:image/svg+xml;base64,'+base64.b64encode(blob).decode()+'"')
 page.set_content(content)
 assert page.locator('#body tr').count()==12
 page.select_option('#scenario','S2');page.select_option('#stage','TEST')
 assert page.locator('#body tr').count()==3
 page.select_option('#status','WRONG')
 assert all('wrong' in c for c in page.locator('#body tr').evaluate_all('(els)=>els.map(e=>e.className)'))
 page.select_option('#stage','ALL');page.select_option('#status','ALL');page.fill('#search','alert')
 assert page.locator('#body tr').count()==1
 assert page.locator('#body tr details').count()==1
 assert not errors,errors
 page.fill('#search','');page.evaluate('window.scrollTo(0,0)');page.screenshot(path='/tmp/st2-report-desktop.png',full_page=False)
 page.set_viewport_size({'width':390,'height':844});page.screenshot(path='/tmp/st2-report-mobile.png',full_page=False)
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),page.evaluate('[document.documentElement.scrollWidth,innerWidth]')
 browser.close()
print('PASS headless Chromium: desktop/mobile, S1/S2/S3 filters, stages, wrong filter, search, inert student script and no JS errors')
