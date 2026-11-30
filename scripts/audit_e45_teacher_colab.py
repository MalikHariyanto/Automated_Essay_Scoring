# Jalankan sebagai CELL BARU di runtime E45 yang baru berhenti.
# Hanya membaca cache: tidak memuat model atau mengulang teacher/training.
import json
from pathlib import Path
import pandas as pd

if 'output' not in globals():
    raise RuntimeError('Jalankan di runtime E45 yang sama, saat variabel output masih tersedia.')
paths=sorted(Path(output).glob('teacher_fold_*.json'))
if not paths:
    raise FileNotFoundError(f'Cache audit teacher tidak ditemukan di {output}. Jangan hapus folder run.')
summary_rows=[]
probability_rows=[]
for path in paths:
    record=json.loads(path.read_text())
    fold=int(path.stem.rsplit('_',1)[1])
    summary_rows.extend({'fold':fold,**row} for row in record.get('summary',[]))
    for index,name in enumerate(['isi','organisasi','kebahasaan','mekanik']):
        rows=[r for r in record.get('candidate_audit',[]) if r['trait_index']==index]
        ok=[r for r in rows if r['forward'].get('status')=='ok' and r['reverse'].get('status')=='ok']
        if not ok:continue
        confidence=pd.Series([min(max(r['forward']['p_A'],r['forward']['p_B']),
                                  max(r['reverse']['p_A'],r['reverse']['p_B'])) for r in ok])
        probability_rows.append({'fold':fold,'trait':name,'n_two_valid_orders':len(ok),
            'confidence_min':confidence.min(),'confidence_median':confidence.median(),
            'confidence_max':confidence.max(),
            'A_preferred_forward':sum(r['forward']['p_A']>r['forward']['p_B'] for r in ok),
            'A_preferred_reverse':sum(r['reverse']['p_A']>r['reverse']['p_B'] for r in ok),
            'order_consistent':sum((r['forward']['p_A']>r['forward']['p_B']) !=
                                   (r['reverse']['p_A']>r['reverse']['p_B']) for r in ok)})
print('ALASAN PENOLAKAN (jumlah menurut filter yang pertama gagal):')
display(pd.DataFrame(summary_rows))
print('CONFIDENCE DAN KONSISTENSI URUTAN (sebelum filter):')
display(pd.DataFrame(probability_rows).round(4))
print('Hanya agregat ditampilkan; tidak ada teks, ID pasangan, atau label individual. Kirim kedua tabel ini untuk diagnosis.')
