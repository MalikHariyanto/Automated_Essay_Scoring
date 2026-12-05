"""Tokenizer audit without manual device selection. Does not train, load encoders, or change research data.

Original window functions are embedded in the notebook by its builder. Supply them
as module globals when using this module from Python (see build script).
"""
import hashlib
import json
import unicodedata
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

DATASET_SHA = '9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'
ROLE_SPECS = {
    'roberta': {'checkpoint':'flax-community/indonesian-roberta-base',
                'revision':'cc5ecee7de8532880ad08d802292a6f42865bc83','maximum':512,'fast':False},
    'bge': {'checkpoint':'BAAI/bge-m3',
            'revision':'5617a9f61b028005a4858fdac845db406aefb181','maximum':1024,'fast':True},
}
CFG = {'context_max_tokens':192,'question_max_tokens':64,'input_format':'single_sequence',
       'roberta':{k:v for k,v in ROLE_SPECS['roberta'].items() if k in ('checkpoint','revision')}}

def audit_one(tok, text, question, reference, role, row_number, cfg=None):
    cfg = CFG if cfg is None else cfg
    spec = ROLE_SPECS[role]
    # Execute the same original function as E48; independently check its output.
    chunks, stats = pair_content_windows(text,(question,reference),tok,spec['maximum'],128,cfg)
    full_answer = tok.encode(text,add_special_tokens=False)
    full_q = tok.encode('Soal: '+question,add_special_tokens=False)
    full_r = tok.encode('\nJawaban referensi: '+reference,add_special_tokens=False)
    qkept = full_q[:cfg['question_max_tokens']]
    rkept = full_r[:cfg['context_max_tokens']-len(qkept)]
    prefix = tok.encode('\nJawaban siswa:\n',add_special_tokens=False)
    assert stats['question_kept']==len(qkept) and stats['reference_kept']==len(rkept)
    assert stats['question_tokens']==len(full_q) and stats['reference_tokens']==len(full_r)
    counts=np.zeros(len(full_answer),dtype=int)
    windows=[]
    assert len(chunks)==len(stats['starts'])==len(stats['answer_positions'])
    for i,(chunk,start,positions) in enumerate(zip(chunks,stats['starts'],stats['answer_positions'])):
        end=min(start+stats['capacity'],len(full_answer));expected=full_answer[start:end]
        actual=[chunk['input_ids'][j] for j in positions]
        assert actual==expected,'Answer tokens changed or reordered'
        # Check the full prepared input, not only the selected answer slice.
        expected_input=tok.build_inputs_with_special_tokens(qkept+rkept+prefix+expected)
        assert chunk['input_ids']==expected_input,'Context/prefix/layout differs from E48'
        assert len(chunk['input_ids'])<=spec['maximum']
        assert len(chunk['attention_mask'])==len(chunk['input_ids'])
        assert set(chunk['attention_mask'])=={1}
        assert not set(positions)&set(stats['reference_positions'][i])
        counts[start:end]+=1
        windows.append({'row_number':row_number,'encoder':role,'window':i+1,
                        'answer_start':start,'answer_end_exclusive':end,'answer_tokens':len(expected),
                        'prepared_tokens':len(chunk['input_ids']),
                        'equal_CLS_pooling_weight':1/len(chunks)})
    assert len(full_answer)>0 and counts.min()>=1,'At least one answer token is uncovered'
    assert stats['answer_tokens_uncovered']==int((counts==0).sum())
    # E48 mask function itself, including padded batch alignment.
    import torch
    qm,am=prompt_answer_masks([stats],max(len(c['input_ids']) for c in chunks),tok.padding_side,'cpu')
    assert am.sum().item()==sum(w['answer_tokens'] for w in windows)
    assert qm.sum().item()==len(qkept)*len(chunks)
    assert not torch.any(qm&am)
    width=qm.shape[1]
    for i,(chunk,start) in enumerate(zip(chunks,stats['starts'])):
        pad=[getattr(tok,'pad_token_id',0)]*(width-len(chunk['input_ids']))
        padded=pad+chunk['input_ids'] if tok.padding_side=='left' else chunk['input_ids']+pad
        assert [v for v,m in zip(padded,am[i].tolist()) if m]==full_answer[start:start+stats['capacity']]
        assert [v for v,m in zip(padded,qm[i].tolist()) if m]==qkept
    unknown=tok.unk_token_id
    def nunk(ids):return sum(v==unknown for v in ids) if unknown is not None else 0
    # Decoded snippets are private outputs. A cut BPE token can decode imperfectly.
    row={'row_number':row_number,'encoder':role,'question_tokens':len(full_q),
         'question_kept':len(qkept),'question_lost':len(full_q)-len(qkept),
         'reference_tokens':len(full_r),'reference_kept':len(rkept),
         'reference_lost':len(full_r)-len(rkept),'answer_tokens':len(full_answer),
         'answer_uncovered':int((counts==0).sum()),'windows':len(chunks),
         'capacity':stats['capacity'],'answer_repeated_tokens':int((counts>1).sum()),
         'max_token_repetitions':int(counts.max()),
         'question_unknown':nunk(full_q),'reference_unknown':nunk(full_r),
         'answer_unknown':nunk(full_answer),
         'question_lost_decoded':tok.decode(full_q[len(qkept):]),
         'reference_lost_decoded':tok.decode(full_r[len(rkept):])}
    return row,windows


def audit_dataset(dataset,tokenizers,output):
    if set(tokenizers)!=set(ROLE_SPECS):
        raise ValueError('Both original tokenizer roles are required.')
    for role,tok in tokenizers.items():
        spec=ROLE_SPECS[role]
        if tok.name_or_path!=spec['checkpoint'] or bool(tok.is_fast)!=spec['fast']:
            raise ValueError('Tokenizer identity/type differs from E48: '+role)
    dataset=Path(dataset);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==DATASET_SHA,'Dataset SHA differs'
    frame=pd.read_excel(dataset,sheet_name='Sheet1')
    columns=['Skor_Isi','Skor_Organisasi','Skor_Tata_Bahasa','Skor_Mekanik']
    valid=frame.loc[(frame[columns]!=0).all(axis=1)]
    assert len(frame)==2690 and len(valid)==2688
    rows=[];windows=[];question_rows=[]
    for role,tok in tokenizers.items():
        print('Audit',role,'with pinned tokenizer; no encoder weights')
        for n,(index,r) in enumerate(valid.iterrows(),1):
            text=clean(r['Jawaban']);q=clean(r['Pertanyaan']);ref=clean(r['Kunci_Jawaban'])
            row,detail=audit_one(tok,text,q,ref,role,int(index)+2)
            row.update(question_number=int(r['No_Soal']),answer_changed_by_clean=text!=r['Jawaban'])
            rows.append(row);windows.extend(detail)
            if n%250==0: print(role,n,'/',len(valid))
        for _,r in valid[['No_Soal','Pertanyaan','Kunci_Jawaban']].drop_duplicates().iterrows():
            q=clean(r['Pertanyaan']);ref=clean(r['Kunci_Jawaban'])
            ids,stats=context_token_ids((q,ref),tok,CFG)
            qfull=tok.encode('Soal: '+q,add_special_tokens=False)
            rfull=tok.encode('\nJawaban referensi: '+ref,add_special_tokens=False)
            question_rows.append({'encoder':role,'question_number':int(r['No_Soal']),
                'question_text':q,'reference_text':ref,'question_tokens':len(qfull),
                'reference_tokens':len(rfull),'question_kept':stats['question_kept'],
                'reference_kept':stats['reference_kept'],
                'kept_context_decoded':tok.decode(ids),
                'question_lost_decoded':tok.decode(qfull[stats['question_kept']:]),
                'reference_lost_decoded':tok.decode(rfull[stats['reference_kept']:])})
    answer=pd.DataFrame(rows);window=pd.DataFrame(windows);contexts=pd.DataFrame(question_rows)
    summary=[]
    for role,g in answer.groupby('encoder'):
        summary.append({'encoder':role,'answers':len(g),
            'answers_question_cut':int((g.question_lost>0).sum()),
            'answers_reference_cut':int((g.reference_lost>0).sum()),
            'unique_contexts_question_cut':int(((contexts.encoder==role)&(contexts.question_tokens>contexts.question_kept)).sum()),
            'unique_contexts_reference_cut':int(((contexts.encoder==role)&(contexts.reference_tokens>contexts.reference_kept)).sum()),
            'answers_with_uncovered_tokens':int((g.answer_uncovered>0).sum()),
            'total_uncovered_answer_tokens':int(g.answer_uncovered.sum()),
            'answers_multiwindow':int((g.windows>1).sum()),'max_windows':int(g.windows.max()),
            'answer_unknown_tokens':int(g.answer_unknown.sum())})
    summary=pd.DataFrame(summary)
    limits=pd.DataFrame([
        {'status':'CHECKED_WITH_REAL_TOKENIZERS','meaning':'Original token IDs, contexts, masks and independently recomputed answer coverage.'},
        {'status':'NOT_CHECKED_TRAINED_FEATURE_QUALITY','meaning':'No encoder/final weights loaded. No claim about semantic loss from CLS/projection.'},
        {'status':'NO_TRAINING_OR_CV','meaning':'No optimizer, refit, prediction or model selection.'},
        {'status':'NO_LABEL_OR_INPUT_CHANGES','meaning':'Source workbook unchanged. Same E48 cleaning and window code.'},
        {'status':'HISTORICAL_CHECK','meaning':'Checks reconstruction from pinned source/tokenizers; not a replay of original Colab memory/cache.'},
        {'status':'SCOPE','meaning':'2688 positive-score answers retained by E48; two zero-score rows remain excluded, not reclassified.'},
        {'status':'CAUSAL_LIMIT','meaning':'Truncation counts do not prove that truncation caused low QWK.'},
    ])
    book=output/'Audit_E48_Input_Window.xlsx'
    with pd.ExcelWriter(book,engine='openpyxl') as writer:
        for name,tab in [('Ringkasan',summary),('Konteks per Soal',contexts),('Per Jawaban',answer),('Per Window',window),('Batas Audit',limits)]:
            tab.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            # Prevent decoded or source strings from being interpreted as Excel formulas.
            for cells in ws.iter_rows():
                for cell in cells:
                    if isinstance(cell.value,str):cell.data_type='s'
    readback=pd.read_excel(book,sheet_name='Ringkasan')
    assert readback.encoder.tolist()==summary.encoder.tolist()
    assert readback.answers.tolist()==[2688,2688]
    assert readback.total_uncovered_answer_tokens.sum()==0
    proof={'status':'completed_real_tokenizers','dataset_sha256':DATASET_SHA,
           'tokenizers':ROLE_SPECS,'config':CFG,'summary':summary.to_dict('records'),
           'limitations':limits.to_dict('records'),'workbook_sha256':hashlib.sha256(book.read_bytes()).hexdigest()}
    (output/'summary.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False))
    archive=output/'Audit_E48_Input_Window.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(book,book.name);z.write(output/'summary.json','summary.json')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    return summary,archive
