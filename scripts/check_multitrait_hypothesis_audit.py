"""Check registry coverage, provenance, source hashes and critical associations."""
import argparse,collections,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'docs/skripsi/bukti/audit_hipotesis'
def check(cache=None):
 data=json.loads((FOLDER/'REGISTER_HIPOTESIS_E1_E56.json').read_text());rows=data['records'];by_id={r['id']:r for r in rows}
 assert len(rows)==len(by_id)==64
 assert {r['number'] for r in rows}==set(range(1,57))
 sources=[s for r in rows for s in r['source_variants']];assert len(sources)==70
 assert len({s['filename'] for s in sources})==70
 assert len(data['legacy_sources'])==5
 assert not by_id['E26']['source_variants'] and by_id['E26']['status']=='historical_prediction_ensemble_no_training'
 assert by_id['E18A']['source_variants'][0]['code_cells']==0
 assert by_id['E45-LLM']['status']=='teacher_preflight_failed_no_student_result'
 moe=by_id['E45-MOE']['result_evidence'][0];assert moe['config']['moe_shared_experts']==2 and 'MoE Validasi B' in moe['table_names']
 assert by_id['E45-MOE']['result_fingerprint_checks'][0]['matched']
 assert any(not x['matched'] for x in by_id['E14']['result_fingerprint_checks'])
 assert by_id['E17C']['status']=='scoring_snapshot_available' and by_id['E17C']['metric_points']
 assert by_id['E55']['status']=='code_available_result_not_received'
 assert by_id['E56']['status']=='running_per_user_result_not_received' and not by_id['E56']['metric_points']
 for id in ['E6','E15','E16','E53']:assert 'encoder_fusion_gate_per_trait' in by_id[id]['families']
 assert 'intertrait_residual_gate' in by_id['E33']['families'] and 'encoder_fusion_gate_per_trait' not in by_id['E33']['families']
 assert 'trait_specific_structural_features' in by_id['E43']['families']
 for query in data['source_scan']:assert query['files_scanned']==75 and not query['hits']
 for source in sources+data['legacy_sources']:
  assert re.fullmatch('[0-9a-f]{64}',source['sha256']) and re.fullmatch('[0-9a-f]{40}',source['commit'])
  assert '/blob/'+source['commit']+'/' in source['url']
  assert source['filename'].endswith('.ipynb') and 'AES_300_' not in source['filename']
 # Verify metric associations rather than selecting the highest-looking row.
 e54=by_id['E54']['metric_points'];assert len([p for p in e54 if p['stage']=='TEST'])==1
 assert next(p for p in e54 if p['stage']=='TEST')['variant']=='E54_00_control'
 e49=by_id['E49']['metric_points'];assert abs(next(p for p in e49 if p['variant']=='KALIBRASI' and p['stage']=='TEST_EXPLORATORY')['macro_QWK_4traits']-.42149528495840355)<1e-12
 assert all(p['n_answers']==1070 for p in by_id['E45-MOE']['metric_points'])
 assert all(p['n_answers'] in [2148,540] for p in by_id['E54']['metric_points'])
 # Serialized audit output must contain no student-level tables/fields.
 banned={'id_jawaban','id_siswa','ID_Jawaban','ID_Siswa','new_answer','new_question','new_reference','rubric_descriptors','Prediksi','Split'}
 def walk(value):
  if isinstance(value,dict):
   assert not set(value)&banned,set(value)&banned
   for v in value.values():walk(v)
  elif isinstance(value,list):
   for v in value:walk(v)
 walk(data)
 if cache:
  cache=Path(cache);files={}
  for name in ['notebook_inventory.json','legacy_inventory.json']:
   for row in json.loads((cache/name).read_text()):files[Path(row['path']).name]=Path(row['path'])
  for source in sources+data['legacy_sources']:
   p=files[source['filename']];assert hashlib.sha256(p.read_bytes()).hexdigest()==source['sha256'],source['filename']
   nb=json.loads(p.read_text());code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
   assert hashlib.sha256(code.encode()).hexdigest()==source['joined_code_sha256']
 print('PASS: coverage E1-E56; 64 cases, 70 reset+5 legacy source notebooks; E26 non-training; E45 MoE/LLM separated; E14 mismatch retained; historical/new-data scopes; E54 test control only; E55/E56 no invented results; no student-level fields'+('; all 75 source byte/code hashes verified' if cache else '')+'.')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--cache');args=parser.parse_args();check(args.cache)
