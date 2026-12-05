# Technical fixture only: exercise real tokenizer classes without external assets.
import os,sys,tempfile,json,importlib.abc,importlib.metadata,importlib.machinery
os.environ.update(USE_TF='0',USE_FLAX='0',USE_TORCH='1',HF_HOME='/tmp/e48-token-class-test')
from pathlib import Path
REPO_ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 sp=root/'sentencepiece';sp.mkdir();(sp/'__init__.py').write_text('class SentencePieceProcessor:\n def __init__(self,*a,**k): raise RuntimeError("Unexpected slow SentencePiece conversion")\n')
 (sp/'sentencepiece_model_pb2.py').write_text('raise RuntimeError("Unexpected incompatible SentencePiece protobuf")\n')
 sys.path.insert(0,tmp)
 original_version=importlib.metadata.version
 importlib.metadata.version=lambda name: '0.2.99' if name=='sentencepiece' else original_version(name)
 class Forbid(importlib.abc.MetaPathFinder,importlib.abc.Loader):
  def find_spec(self,fullname,path=None,target=None):
   if fullname=='tensorflow' or fullname.startswith(('google.protobuf','tensorflow.','sentencepiece.sentencepiece_model_pb2')):
    return importlib.machinery.ModuleSpec(fullname,self,is_package=fullname in ('tensorflow','google.protobuf'))
  def create_module(self,spec):return None
  def exec_module(self,module):raise RuntimeError('Forbidden dependency imported: '+module.__name__)
 sys.meta_path.insert(0,Forbid())
 from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers,processors
 from transformers import AutoTokenizer
 import transformers.convert_slow_tokenizer as conversion
 conversion.import_protobuf=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('Unexpected protobuf converter'))
 t=Tokenizer(models.BPE(unk_token='<unk>'));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel()
 t.train_from_iterator(['Soal: Apa maksud kalimat? Jawaban referensi: gagasan jelas. Jawaban siswa: kalimat uji.']*4,trainers.BpeTrainer(vocab_size=280,special_tokens=['<s>','<pad>','</s>','<unk>','<mask>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
 t.post_processor=processors.RobertaProcessing(sep=('</s>',2),cls=('<s>',0),add_prefix_space=False)
 fixtures={}
 for role,klass,fast in [('roberta','RobertaTokenizer',False),('bge','XLMRobertaTokenizer',True)]:
  folder=root/role;folder.mkdir();t.save(str(folder/'tokenizer.json'));t.model.save(str(folder))
  (folder/'tokenizer_config.json').write_text(json.dumps({'tokenizer_class':klass,'add_prefix_space':False,'bos_token':'<s>','eos_token':'</s>','sep_token':'</s>','cls_token':'<s>','unk_token':'<unk>','pad_token':'<pad>','mask_token':'<mask>'}))
  extra={'tokenizer_file':str(folder/'tokenizer.json'),'from_slow':False} if fast else {}
  tok=AutoTokenizer.from_pretrained(str(folder),use_fast=fast,**extra)
  if role=='roberta':tok._aes_reference_fast=AutoTokenizer.from_pretrained(str(folder),use_fast=True,tokenizer_file=str(folder/'tokenizer.json'),from_slow=False)
  fixtures[role]=tok
  ids=tok.encode('Kalimat uji.',add_special_tokens=False);assert ids and tok.decode(ids)=='Kalimat uji.'
  print(role,type(tok).__name__,'encode/decode OK without protobuf/TF/SentencePiece conversion')
 import torch
 sys.path.insert(0,str(REPO_ROOT/'scripts'))
 from build_e48_token_audit_notebook import original_functions
 ns={'torch':torch,'AutoTokenizer':AutoTokenizer};exec('import unicodedata\n'+original_functions(),ns)
 exec((REPO_ROOT/'scripts/audit_e48_token_coverage.py').read_text(),ns)
 for role,tok in fixtures.items():
  for text in ['Kalimat uji.','Kalimat uji untuk audit. '*180]:
   r,w=ns['audit_one'](tok,text,'Apa maksudnya?','Jawaban singkat untuk pengujian.',role,0)
   assert r['answer_uncovered']==0
 print('PASS: actual AutoTokenizer classes + original window/mask audit on short/long synthetic inputs. No original pretrained tokenizer assets or research results.')
