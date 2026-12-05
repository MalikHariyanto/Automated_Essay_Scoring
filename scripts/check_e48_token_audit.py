"""Technical synthetic-token tests. Never evidence of real E48 token counts."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
import nbformat
from build_e48_token_audit_notebook import original_functions, ROOT

n=json.loads((ROOT/'notebooks/audits/Audit_E48_Input_Token_Window.ipynb').read_text())
nbformat.validate(nbformat.from_dict(n))
code=[''.join(c['source']) for c in n['cells'] if c['cell_type']=='code']
assert hashlib.sha256('\n'.join(code).encode()).hexdigest()==n['metadata']['aes_audit']['code_sha256']
for s in code:
 if not s.startswith('!'):compile(s,'cell','exec')
setup=next(s for s in code if 'subprocess.check_call' in s)
assert setup.index("os.environ['USE_TF'] = '0'")<setup.index('subprocess.check_call')
assert 'google.protobuf' not in setup and 'protobuf>=' not in setup and 'sentencepiece>=' not in setup
assert 'import_protobuf' not in '\n'.join(code)
assert "filename='tokenizer.json'" in '\n'.join(code) and 'from_slow=False' in '\n'.join(code)
original=original_functions();assert original in code
ns={'torch':torch,'AutoTokenizer':None}
exec('import unicodedata\n'+original,ns)
exec((ROOT/'scripts/audit_e48_token_coverage.py').read_text(),ns)

class CharacterTokenizer:
    """Fixture only. This is not BGE/RoBERTa tokenization."""
    unk_token_id=999999
    padding_side='right'
    def encode(self,text,add_special_tokens=False):return [ord(c)+10 for c in text]
    def decode(self,ids):return ''.join(chr(c-10) for c in ids)
    def __call__(self,text,**kwargs):return {'input_ids':self.encode(text),'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def num_special_tokens_to_add(self,pair=False):return 4 if pair else 2
    def build_inputs_with_special_tokens(self,a,b=None):return [0]+list(a)+([1,1]+list(b) if b is not None else [])+[1]

count=0
for role in ['roberta','bge']:
 for padding in ['left','right']:
  tok=CharacterTokenizer();tok.padding_side=padding
  for size in [1,250,300,301,700,2000]:
   r,w=ns['audit_one'](tok,'x'*size,'q'*100,'r'*300,role,2)
   assert r['answer_uncovered']==0 and r['question_lost']>0 and r['reference_lost']>0
   assert r['question_lost_decoded']=='q'*(106-64)
   assert abs(sum(x['equal_CLS_pooling_weight'] for x in w)-1)<1e-12
   assert max(x['prepared_tokens'] for x in w)<=ns['ROLE_SPECS'][role]['maximum']
   count+=1
r,w=ns['audit_one'](CharacterTokenizer(),'answer','q','r','roberta',2)
assert r['question_lost']==r['reference_lost']==r['answer_uncovered']==0
original_window=ns['pair_content_windows']
def broken(*args,**kw):
 chunks,stats=original_window(*args,**kw);chunks[0]['input_ids'][stats['answer_positions'][0][0]]+=1;return chunks,stats
ns['pair_content_windows']=broken
try:ns['audit_one'](CharacterTokenizer(),'answer','q','r','roberta',2)
except AssertionError:pass
else:raise AssertionError('Changed answer token not detected')
def missing(*args,**kw):
 chunks,stats=original_window(*args,**kw)
 # Remove an entire window and matching bookkeeping: check coverage independently.
 if len(chunks)>1:
  chunks=chunks[1:]
  for k in ['starts','answer_positions','reference_positions','segments']:stats[k]=stats[k][1:]
 return chunks,stats
ns['pair_content_windows']=missing
try:ns['audit_one'](CharacterTokenizer(),'a'*2000,'q','r','roberta',2)
except AssertionError:pass
else:raise AssertionError('Missing source token interval not detected')
ns['pair_content_windows']=original_window
# Check actual schema/hash only. This does not tokenize real answers.
source=ROOT/'datasets/penelitian/Dataset_AES_4Sekolah.xlsx'
if source.exists():
    raw=source.read_bytes()
else:
    from urllib.request import urlopen
    with urlopen('https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/8f1fd236b9b53dd08e0547914dc39bb1ab312e79/datasets/penelitian/Dataset_AES_4Sekolah.xlsx',timeout=60) as response:raw=response.read()
assert hashlib.sha256(raw).hexdigest()==ns['DATASET_SHA']
print(f'PASS: schema/fingerprint/native code/original functions; {count+1} synthetic window cases; left/right padding; question/reference cut and intact cases; overlap and pool weights; deliberate token corruption and missing interval rejected; dataset hash. REAL TOKENIZERS NOT RUN.')
