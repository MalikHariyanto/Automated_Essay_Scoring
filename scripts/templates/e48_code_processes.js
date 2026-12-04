// Scoped to the E48 book; the shared single-trait reader stays unchanged.
const e48OriginalRenderCode=renderCode;
let e48ProcessFrame=0;
function e48ProcessPosition(){
 if(!canvasAll()||!$('e48ProcessNav'))return;
 const root=$('codeScroll'),top=root.getBoundingClientRect().top;
 const sections=Array.from($('codeLines').querySelectorAll('.e48-process-section'));
 let active=sections[0];for(const section of sections){if(section.getBoundingClientRect().top<=top+18)active=section;else break;}
 if(!active)return;const index=Number(active.dataset.processIndex),process=D.processes[index];
 sections.forEach(section=>section.classList.toggle('is-reading',section===active));
 $('e48ProcessSelect').value=process.id;$('e48ProcessPrev').disabled=index===0;$('e48ProcessNext').disabled=index===D.processes.length-1;
 const anchor=readingAnchor(),range=process.ranges.find(r=>r.cell===anchor?.cell&&Number(anchor.line)>=r.start&&Number(anchor.line)<=r.end)||process.ranges[0];
 const block=cells.get(range.cell),line=range.cell===anchor?.cell?Math.max(range.start,Math.min(range.end,Number(anchor.line))):range.start;
 $('e48ProcessLocation').textContent='Proses '+process.number+'/'+D.processes.length+' · '+process.kind+' · Blok '+String(block.ordinal).padStart(2,'0')+' · Cell '+(block.index+1)+' · Baris '+line+'/'+block.htmlLines.length;
 // Copy active block follows the visible source, including a split source cell.
 state.cell=block.index;$('cellSelect').value=block.index;
}
function e48ScheduleProcess(){if(e48ProcessFrame)return;e48ProcessFrame=requestAnimationFrame(()=>{e48ProcessFrame=0;e48ProcessPosition()});}
function e48GoProcess(id){
 const target=document.getElementById(id);if(!target||!canvasAll())return;
 const root=$('codeScroll');root.scrollTop+=target.getBoundingClientRect().top-root.getBoundingClientRect().top;
 e48ProcessPosition();
}
function e48MountProcessNav(){
 if($('e48ProcessNav'))return;
 const nav=node('nav',undefined,'e48-process-nav');nav.id='e48ProcessNav';nav.setAttribute('aria-label','Navigasi proses kode E48');
 const row=node('div',undefined,'e48-process-controls'),label=node('label','Lompat proses');label.htmlFor='e48ProcessSelect';
 const select=node('select');select.id='e48ProcessSelect';for(const p of D.processes){const option=node('option',String(p.number).padStart(2,'0')+' · '+p.title);option.value=p.id;select.append(option)}
 select.addEventListener('change',()=>e48GoProcess(select.value));
 const previous=node('button','←','mini-button'),next=node('button','→','mini-button');previous.id='e48ProcessPrev';next.id='e48ProcessNext';
 previous.setAttribute('aria-label','Proses sebelumnya');next.setAttribute('aria-label','Proses berikutnya');
 previous.onclick=()=>{const i=D.processes.findIndex(p=>p.id===select.value);if(i>0)e48GoProcess(D.processes[i-1].id)};
 next.onclick=()=>{const i=D.processes.findIndex(p=>p.id===select.value);if(i<D.processes.length-1)e48GoProcess(D.processes[i+1].id)};
 const location=node('p');location.id='e48ProcessLocation';location.setAttribute('aria-label','Posisi kode yang sedang dibaca');
 row.append(label,select,previous,next);nav.append(row,location);$('codeDialog').insertBefore(nav,$('pane-code'));
}
function e48DivideProcesses(){
 const all=canvasAll();$('codeDialog').classList.toggle('e48-process-mode',all);
 if(!all){$('e48ProcessNav')?.remove();return;}
 const root=$('codeLines'),originals=new Map(Array.from(root.children).filter(el=>el.classList.contains('canvas-code-block')).map(el=>[Number(el.dataset.cell),el]));
 const fragment=document.createDocumentFragment();
 for(const [index,process] of D.processes.entries()){
  const section=node('section',undefined,'e48-process-section');section.id=process.id;section.dataset.processIndex=index;section.setAttribute('aria-labelledby',process.id+'-title');
  const header=node('header',undefined,'e48-process-heading'),number=node('span',String(process.number).padStart(2,'0'),'e48-process-number'),text=node('div');
  const title=node('h3',process.title);title.id=process.id+'-title';text.append(node('small',process.kind+' · PROSES '+process.number+'/'+D.processes.length),title,node('p',process.description));header.append(number,text);section.append(header);
  for(const range of process.ranges){
   const block=cells.get(range.cell),original=originals.get(range.cell),part=node('section',undefined,'canvas-code-block e48-process-block');part.dataset.cell=range.cell;
   const heading=node('header',undefined,'canvas-block-heading');heading.append(node('small','BLOK '+String(block.ordinal).padStart(2,'0')+' · CELL '+(block.index+1)+' · BARIS '+range.start+'–'+range.end),node('h4',block.title));part.append(heading);
   for(const child of Array.from(original.children)){
    const line=child.classList.contains('annotation-segment')?Number(child.dataset.start):child.classList.contains('code-line')?Number(child.dataset.line):0;
    if(line>=range.start&&line<=range.end)part.append(child);
   }
   section.append(part);
  }
  fragment.append(section);
 }
 root.replaceChildren(fragment);e48MountProcessNav();e48ProcessPosition();e48ScheduleProcess();
}
renderCode=function(){e48OriginalRenderCode();e48DivideProcesses();};
$('codeScroll').addEventListener('scroll',e48ScheduleProcess,{passive:true});
window.addEventListener('resize',e48ScheduleProcess);
// Expanding a detailed note changes the reading position without a scroll event.
$('codeLines').addEventListener('toggle',e48ScheduleProcess,true);
