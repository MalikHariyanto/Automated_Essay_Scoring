"""Verify literature provenance, exact E48 source, and offline reader interactions."""
import hashlib, html, json, re, threading
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass

def check():
 lit=json.loads((ROOT/'templates/aes_study/literature.json').read_text());papers={p['id']:p for p in lit['papers']}
 archive=json.loads((ROOT/'eksperimen/03_tiga_input_multi_trait/output/checkpoints/E48.json').read_text())
 cfg=next(c['config'] for c in archive['candidate_configurations'] if c['candidate']=='E48_00_control')
 for row in lit['hyperparameters']:
  assert row['value']==cfg[row['key']],row['key'];assert row['paper'] in papers
 for row in lit['metrics']:
  assert row['paper']=='E48' or row['paper'] in papers
  if row['paper']=='E48':
   actual=next(r for r in archive['tables']['Metrik OOF dan Test'] if r['stage']=='TEST' and r['candidate']=='E48_00_control' and r['output']==row['trait'])
   for key in ['RMSE','Pearson','QWK','AC2']:assert row[key]==actual[key],(row['trait'],key)
   assert row['NRMSE']==row['RMSE']/(3 if row['trait']=='isi' else 1)
  else:assert all(row[k] is None for k in ['RMSE','NRMSE','Pearson','AC2'])
 for p in papers.values():
  assert all(p.get(k) for k in ['title','authors','year','venue','url','finding','use','limit','evidence'])
  if p['status']=='venue_verified':assert p['index'] and p['index']['quartile'] in ['Q1','Q2','Q3']
 out=ROOT/'outputs/e48-learning-check';out.mkdir(parents=True,exist_ok=True)
 server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT)));threading.Thread(target=server.serve_forever,daemon=True).start();url='http://127.0.0.1:'+str(server.server_port)
 try:
  with sync_playwright() as pw:
   browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
   context=browser.new_context(viewport={'width':1440,'height':1000},reduced_motion='reduce');page=context.new_page();page.set_default_timeout(7000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto(url+'/belajar/sidang-7-hari/index.html#literature');context.set_offline(True)
   expect(page.locator('.lit-paper')).to_have_count(6)
   page.locator('#lit-next').click();expect(page.locator('.lit-paper')).to_have_count(6)
   page.locator('#lit-prev').click();page.locator('.lit-paper summary').first.click();expect(page.locator('.lit-paper[open]')).to_have_count(1)
   for tab in ['gap','hyper','evaluation','standards']:
    page.locator('[data-lit-tab="'+tab+'"]').click()
    if tab=='hyper':
     expect(page.locator('.lit-parameter')).to_have_count(39)
     page.locator('#lit-group').select_option(label='Optimizer');assert page.locator('.lit-parameter').count()>0
     page.locator('#lit-group').select_option('all');page.locator('#lit-search').fill('encoder');assert 0<page.locator('.lit-parameter').count()<39
     page.locator('#lit-search').fill('');page.locator('.lit-parameter summary').first.click()
    if tab=='evaluation':
     expect(page.locator('tbody tr')).to_have_count(12)
     for metric in ['error','Pearson','AC2','QWK']:
      page.locator('#lit-metric').select_option(metric)
      expect(page.locator('tbody tr')).to_have_count(12)
     page.locator('#lit-status').select_option('venue_verified');expect(page.locator('tbody tr')).to_have_count(0)
     page.locator('#lit-status').select_option('all');page.locator('#lit-search').fill('TRATES');assert 0<page.locator('tbody tr').count()<12
     page.locator('#lit-search').fill('');page.locator('tbody details summary').first.click()
    for width in [1440,1024,768,390,320]:
     page.set_viewport_size({'width':width,'height':1000});assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),('literature',tab,width)
    if tab=='evaluation':
     page.screenshot(path=str(out/'metrics-mobile.png'),full_page=True);page.set_viewport_size({'width':1440,'height':1000});page.screenshot(path=str(out/'metrics-desktop.png'),full_page=True)
   context.set_offline(False);page.goto(url+'/docs/Belajar_Kode_E48_MultiTrait.html');context.set_offline(True)
   data=page.evaluate('MLPStudy.data');nb=json.loads((ROOT/'notebooks/multitrait_reset/AES_Reset_E48_S3_Bayesian_MultiTrait_Total_GPU.ipynb').read_text())
   assert len(data['cells'])==22;assert len(data['chapters'])==22;assert data['coverage']['annotations']==121
   for chapter,c in enumerate(data['cells']):
    print('Checking source block',chapter+1,flush=True)
    assert c['source']==''.join(nb['cells'][c['index']]['source'])
    assert c['sha256']==hashlib.sha256(c['source'].encode()).hexdigest()
    assert [html.unescape(re.sub('<[^>]+>','',l)) for l in c['htmlLines']]==c['source'].split('\n')
    for n in c['notes']:assert n['anchor']==c['source'].split('\n')[n['line']-1].strip()
    page.evaluate('(n)=>MLPStudy.openChapter(n)',chapter);page.evaluate("MLPStudy.setTab('code')")
    expect(page.locator('.code-line')).to_have_count(len(c['htmlLines']));expect(page.locator('.margin-note')).to_have_count(len(c['notes']))
    page.locator('.line-number.pin').first.click()
    if c['role']=='joint_models':
     page.set_viewport_size({'width':1440,'height':1000});page.locator('.margin-note details summary').first.click();page.locator('#reader').scroll_into_view_if_needed();page.screenshot(path=str(out/'sticky-desktop.png'))
    for width in [1440,390,320]:
     page.set_viewport_size({'width':width,'height':1000});assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),('code',chapter,width)
   page.set_viewport_size({'width':1440,'height':1000});page.evaluate('MLPStudy.openChapter(6)');page.locator('#expandCode').click();expect(page.locator('#codeDialog')).to_be_visible()
   expect(page.locator('.code-line')).to_have_count(data['coverage']['code_lines']);expect(page.locator('.margin-note')).to_have_count(121)
   page.locator('#codeTools > summary').click();page.locator('#codeFind').fill('joint_loss');assert page.locator('.find-match').count()>0
   page.locator('#codeFind').fill('');page.locator('#canvasModeToggle').click();assert page.locator('.code-line').count()<2210
   page.locator('#marginNotesToggle').click();expect(page.locator('.note-pane .sticky-note')).to_have_count(1)
   page.locator('#marginNotesToggle').click();page.locator('#closeCode').click();expect(page.locator('#codeDialog')).not_to_be_visible()
   for tab in ['output','excel','guide']:
    page.evaluate('(t)=>MLPStudy.setTab(t)',tab)
   page.evaluate("MLPStudy.setTab('excel')");expect(page.locator('.e48-evidence table')).to_have_count(2)
   assert 'Eksperimen 6' not in page.locator('body').inner_text();assert not errors,errors
   browser.close()
 finally:server.shutdown();server.server_close()
 print('PASS: 21 papers, 39 exact config values, 12 metric rows; 22 exact code cells, 121 anchored notes; offline/filter/mobile/fullscreen checks.')
if __name__=='__main__':check()
