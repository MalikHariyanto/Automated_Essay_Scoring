"""Exercise visual lessons at desktop/mobile sizes, offline, with keyboard interaction."""
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from check_aes_study_site import serve,ROOT

def check():
 with serve() as url,sync_playwright() as p:
  browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
  context=browser.new_context(viewport={'width':1440,'height':1000},reduced_motion='reduce')
  page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(url);context.set_offline(True)
  out=ROOT/'outputs/study-visual-check';out.mkdir(parents=True,exist_ok=True)
  interactions=0
  for chapter in range(1,15):
   page.evaluate('(n)=>location.hash="chapter/"+n',chapter)
   page.wait_for_function('(n)=>current==="chapter/"+n',arg=chapter)
   if chapter==1:
    expect(page.locator('.research-argument li')).to_have_count(6)
    expect(page.locator('.research-argument li').first).to_contain_text('manual')
    expect(page.locator('.research-argument li').nth(2)).to_contain_text('S1 RoBERTa')
   expect(page.locator('.concept-leaf')).to_have_count(3)
   expect(page.locator('.process-node')).to_have_count(4)
   expect(page.locator('.answer-option')).to_have_count(3)
   assert page.locator('.theory-unit').count()>0
   assert page.locator('.theory-unit[open]').count()==0
   for concept in range(3):
    page.locator(f'[data-lesson-concept="{concept}"]').click()
    expect(page.locator(f'[data-lesson-concept="{concept}"]')).to_have_attribute('aria-pressed','true')
    expect(page.locator('#concept-explain h3')).to_have_text('Dalam penelitianmu · E48')
    expected=page.evaluate('([n,i])=>DATA.chapters[n-1].lesson.concepts[i].research',[chapter,concept])
    assert page.locator('#concept-explain .research-context p').all_text_contents()==expected
    assert page.locator('#concept-explain .research-sources a').count()>=2
   page.locator('[data-lesson-step="3"]').click()
   expect(page.locator('#step-count')).to_have_text('4')
   expect(page.locator('#step-next')).to_be_disabled()
   page.locator('#step-prev').focus();page.keyboard.press('Enter')
   expect(page.locator('#step-count')).to_have_text('3')
   page.locator('#check-lesson').click();expect(page.locator('#lesson-feedback')).to_contain_text('Pilih satu')
   answer=page.evaluate('(n)=>DATA.chapters[n-1].lesson.quiz.answer',chapter)
   page.locator(f'input[name="lesson-answer"][value="{(answer+1)%3}"]').check()
   page.locator('#check-lesson').click();expect(page.locator('#lesson-feedback')).to_contain_text('Belum tepat')
   page.locator(f'input[name="lesson-answer"][value="{answer}"]').check()
   page.locator('#check-lesson').click();expect(page.locator('#lesson-feedback')).to_contain_text('Tepat.')
   page.locator('.theory-unit summary').first.click()
   expect(page.locator('.theory-unit').first).to_have_attribute('open','')
   interactions+=10
   for width in (1440,1024,768,390,320):
    page.set_viewport_size({'width':width,'height':1000})
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),(chapter,width)
   if chapter in (7,9,12):
    page.set_viewport_size({'width':1440,'height':1000});page.evaluate('scrollTo(0,0)')
    page.screenshot(path=str(out/f'chapter-{chapter}-desktop.png'),full_page=True)
  page.evaluate('location.hash="chapter/8"');page.wait_for_function('current==="chapter/8"')
  page.locator('[data-fold="4"]').click()
  expect(page.locator('[data-fold-part="4"]')).to_have_class('valid')
  expect(page.locator('.fold-grid .valid')).to_have_count(1)
  page.evaluate('location.hash="chapter/9"');page.wait_for_function('current==="chapter/9"')
  page.locator('#range-trait').select_option('1');expect(page.locator('#relative-value')).to_have_text('0,60')
  page.locator('#raw-rmse').fill('0.3');expect(page.locator('#relative-value')).to_have_text('0,30')
  page.locator('#range-trait').select_option('3');expect(page.locator('#relative-value')).to_have_text('0,10')
  page.set_viewport_size({'width':390,'height':844});page.evaluate('scrollTo(0,0)');page.screenshot(path=str(out/'mobile-lesson.png'),full_page=True)
  page.locator('#menu').click();page.locator('#theme').click();page.keyboard.press('Escape');page.screenshot(path=str(out/'mobile-dark.png'),full_page=True)
  assert not errors,errors
  browser.close()
 print(f'PASS:14 visual chapters;{interactions} concept/step/quiz/theory interactions;70 responsive checks;fold and RMSE simulators;keyboard;offline;no JS errors.')
if __name__=='__main__':check()
