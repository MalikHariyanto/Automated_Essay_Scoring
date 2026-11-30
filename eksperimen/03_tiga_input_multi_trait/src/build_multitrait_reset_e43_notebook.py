"""E43: E41 plus four zero-initialized, trait-specific representation paths."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from build_multitrait_reset_e41_notebook import BASE,GROUP,ROOT,NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot,replace

NAME='AES_Reset_E43_S3_Empat_Jalur_Trait_T4.ipynb'
MARKER='__RESET_E43_CODE_SHA256__'
INTRO='''# E43 · Empat jalur khusus trait, kontrol E41

Satu model S3 dilatih dari pretrained awal; BUKAN gabung prediksi E40/E41/E42.
Tambahan: Isi maskedmean token jawaban; Organisasi urutan kalimat+BiGRU32/arah;
Kebahasaan8fitur permukaan; Mekanik10indikator ortografis. Empat residual masuk
hidden64 dengan finalweight awalnol. CLS/fusion/attention E41 tetap, sehingga
prediksi evalawal sama kontrol. BiGRU dipaksa FP32 untuk kompatibilitas T4.
LR baru3e-5,126016parameter tambahan; bukan nilai optimum dari paper.

MSE/CEoff/EMA/dropoutlama/LRencoder5e-6/modullama1e-4/rubrik3e-5/split/seed E41
tetap. Scalerfitur hanya fit trainingfold dan tersimpan dalam model/EMA. Token
jawaban yang overlap dirata-ratakan menurut posisi asli sebelum pooling; tidak
ada token dibuang atau kalimat dipotong. Satu encoder forward per microbatch.
Fitur tidak membaca labelguru; indikator bukan otomatis kesalahan/skor rendah.
Pengaruh lintastrait tetap mungkin karena encoder dan attention berbagi informasi.

Pilih runtime GPU CUDA (T4/L4 didukung),Runall,hubungkanDrive,dataset sama,unggah Rubrik_AES_Guru_E35.xlsx.
GPU dan dtype aktual dicatat; L4 bukan kontrol runtime identik dengan E41 T4.
Upload ulangrubrik aktif, hanya sheetRubrik. Lima fold seed45–49,25epoch/patience5.
Tanpa HPO/refit/test. Folder E43 sendiri, cache E41/E42 tidak dipakai sebagai hasil.
Preflight offset seluruh development berjalan sebelum encoding/CV. Tokenizer input
encoder tetap slow; companion lokal hanya offset,ID harus sama persis.
Progres tampil per fold, termasuk scalertrainonly, parameterbaru dan diagnostik.
ZIP Hasil_AES_Reset_E43_Validasi_04_05.zip:Excel04/05+manifest seperti E41/E42,
plus Diagnostik Jalur B,Scaler Fitur Fold,LRgroup dan perbandingan E41/E42/E40.

Dukungan literatur/keterbatasan:Choi2026(DMKD,venueQ1 SJR2025) mendukung
pertimbangan fiturlinguistik dan trait;ELLIPSE2023/PERSUADE2024 mendukung konstruk.
Maskedmean/sentenceBiGRU/dimensi/fitur E43 adalah adaptasi lokal;belum ada sumber
langsung semua modul yang terverifikasi memenuhi filter5tahun/Q1–Q3/SINTA1–2.
Jangan mengeklaim seluruh paket resep paper atau hasil/perbaikan GPU sudah ada.
Rancangan/bukti lengkap:docs/skripsi/RANCANGAN_E43_TRAIT_SPECIFIC.md diGitHub.
'''


def build():
    base=BASE.parent/SOURCE_NAME;raw=base.read_bytes();n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    refs={r:json.loads((GROUP/f'output/checkpoints/{r}.json').read_text()) for r in ['E41','E42']}
    helpers=(ROOT/'scripts/reset_e43_trait_modules.py').read_text()
    features,rest=helpers.split('\ndef token_sentence_ids',1)
    structure,module=('def token_sentence_ids'+rest).split('\nclass TraitSpecificResiduals',1)
    new_cells=[]
    for i,c in enumerate(n['cells']):
        role=c['metadata'].get('aes_multitrait_role');s=c['source'].replace(old,MARKER)
        if role not in ['rubric_settings','rubric_validation','rubric_bge_execute']:s=s.replace('E41','E43').replace('e41','e43')
        if i==0:s=INTRO
        elif role=='hyperparameters':s+='\n# LR pilot lokal untuk seluruh jalur baru.\nTRAIT_MODULE_LR = 3e-5\n'
        elif role=='prepare':
            begin=s.index('def require_t4_for_control():')
            end=s.index('cfg = config(',begin)
            s=s[:begin]+"""def require_cuda_for_e43():
    if not torch.cuda.is_available():
        raise RuntimeError('E43 membutuhkan GPU CUDA. Pilih runtime GPU, lalu Run all.')
    actual = torch.cuda.get_device_name(0)
    print('GPU aktual E43:', actual)
    if 'T4' not in actual:
        print('Pembanding E41/E42 memakai T4; hasil ini dicatat sebagai runtime berbeda, bukan kontrol T4 identik.')
    return actual

require_cuda_for_e43()
print('Runtime aktual:', runtime_information())

"""+s[end:]
            s=s.replace("'distribution_ce_weight': DISTRIBUTION_CE_WEIGHT,", "'distribution_ce_weight': DISTRIBUTION_CE_WEIGHT, 'trait_module_lr': TRAIT_MODULE_LR, 'trait_specific_paths': 'mean_sentence_gru_surface_v1',")
            text='\n'.join(f"{r}_REFERENCE = {snapshot(r)!r}\n{r}_FOLD_REFERENCE = {[v for v in refs[r]['tables']['Pilihan Checkpoint'] if v['pilihan']=='B']!r}"for r in refs)
            s=s.replace('output = run_folder(cfg, bundle)',text+'\noutput = run_folder(cfg, bundle)')
        elif role=='definition:SingleScoreModel':
            for name,source in [('trait_features',features),('trait_structure',structure),('trait_module_class','class TraitSpecificResiduals'+module)]:
                nc=deepcopy(c);nc['source']=source;nc['metadata']['aes_multitrait_role']=name;nc['outputs']=[];nc['execution_count']=None;new_cells.append(nc)
            s=s.replace('mapping, index, rubric_vector):','mapping, index, rubric_vector, extra_state=None):')
            s=replace(s,{'        return dropout(activation(state))': '        if extra_state is not None:\n            state = state + extra_state.to(state.dtype)\n        return dropout(activation(state))'})
            anchor='    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, return_features=False, return_distribution=False):'
            s=replace(s,{anchor:'''        with torch.random.fork_rng(devices=[]):
            self.trait_modules = TraitSpecificResiduals()
        self.register_buffer('surface_mean', torch.zeros(18))
        self.register_buffer('surface_std', torch.ones(18))

    def fit_surface_scaler(self, texts, training):
        mean, std = fit_surface_statistics(texts, training)
        self.surface_mean.copy_(torch.as_tensor(mean,device=self.surface_mean.device))
        self.surface_std.copy_(torch.as_tensor(std,device=self.surface_std.device))
        return [{'feature':name,'training_mean':float(mean[i]),'training_std':float(std[i]),'n_training':len(training)}
                for i,name in enumerate(SURFACE_FEATURE_NAMES)]

    def forward(self, windows, mapping, n_essays, bge, question_mask, answer_mask, return_features=False, return_distribution=False, structure=None, surface=None):
        if structure is None or surface is None or surface.shape != (n_essays,18):
            raise ValueError('E43 membutuhkan struktur token dan18fitur per jawaban.')
        scaled_surface = (surface.float()-self.surface_mean)/self.surface_std
        if not torch.isfinite(scaled_surface).all():
            raise ValueError('Fitur ternormalisasi tidak finite.')'''})
            s=replace(s,{'            states.append(self.head.trait_state(fusion, hidden, question_mask, answer_mask, mapping, index, self.rubric_vectors[index]))': '''            extra = self.trait_modules(name,hidden,structure,scaled_surface,n_essays)
            states.append(self.head.trait_state(fusion, hidden, question_mask, answer_mask, mapping, index, self.rubric_vectors[index], extra_state=extra))'''})
        elif role=='definition:Engine':
            s=s.replace("        self.tokenizer = roberta_tokenizer or tokenizer(cfg, 'roberta')", "        self.tokenizer = roberta_tokenizer or tokenizer(cfg, 'roberta')\n        self._trait_input_cache = {}")
            anchor='        return self.model(question_mask=question_mask,'
            s=replace(s,{anchor:'''        records, raw_features = [], []
        for index in ids:
            text = self.texts[index]
            if text not in self._trait_input_cache:
                self._trait_input_cache[text] = (token_sentence_ids(text,self.tokenizer), surface_features(text))
            record, values = self._trait_input_cache[text]
            records.append(record); raw_features.append(values)
        structure = answer_structure(details,records,windows['input_ids'].shape[1],self.tokenizer.padding_side,self.device)
        surface = torch.as_tensor(np.stack(raw_features),dtype=torch.float32,device=self.device)
        return self.model(structure=structure, surface=surface, question_mask=question_mask,'''})
        elif role=='definition:optimizer_groups':
            s=s.replace("'rubric': []}","'rubric': [], 'trait_modules': []}")
            s=s.replace("        elif name.startswith('projection.'):","        elif name.startswith('trait_modules.'):\n            group = 'trait_modules'\n        elif name.startswith('projection.'):")
            s=s.replace("'rubric': cfg['rubric_lr']}","'rubric': cfg['rubric_lr'], 'trait_modules': cfg['trait_module_lr']}")
            s=s.replace('    result = [', "    if not math.isfinite(cfg['trait_module_lr']) or cfg['trait_module_lr'] <= 0:\n        raise ValueError('LR jalur baru harus positif dan finite.')\n    result = [")
        elif role=='definition:fit':
            s=s.replace('    engine = Engine(model,', "    scaler_audit = model.fit_surface_scaler(bundle.texts,training)\n    print(f'Scaler18fitur hanya fit {len(training)} jawaban training; parameter baru: {sum(p.numel() for p in model.trait_modules.parameters())}',flush=True)\n    engine = Engine(model,",1)
            s=s.replace('    groups = optimizer_groups(model, cfg)', '    ema_engine._trait_input_cache = engine._trait_input_cache\n    groups = optimizer_groups(model, cfg)',1)
            s=s.replace("'inference_weights': 'ema',", "'surface_scaler': scaler_audit, 'tokenizer_offsets': {'encoder_tokenizer':type(engine.tokenizer).__name__, 'offset_mode':'converted_slow_local' if hasattr(engine.tokenizer,'_aes_e43_offsets_backend') else 'native_offsets', 'answer_id_parity':True}, 'inference_weights': 'ema',",1)
        elif role=='fold_helpers':
            s=s.replace('        del engine, model', "        info['trait_paths_B'] = model.trait_modules.report()\n        del engine, model",1)
        elif role=='validation_report':
            s=s.replace("('E40', E40_REFERENCE, E40_FOLD_REFERENCE)]", "('E40', E40_REFERENCE, E40_FOLD_REFERENCE), ('E41', E41_REFERENCE, E41_FOLD_REFERENCE), ('E42', E42_REFERENCE, E42_FOLD_REFERENCE)]")
            s=s.replace("            'Konfigurasi': pd.DataFrame", "            'Diagnostik Jalur B': pd.DataFrame([{'fold':number,**row} for number,result in sorted(fold_results.items()) for row in result['training']['trait_paths_B']]),\n            'Scaler Fitur Fold': pd.DataFrame([{'fold':number,**row} for number,result in sorted(fold_results.items()) for row in result['training']['surface_scaler']]),\n            'Audit Tokenizer Offset': pd.DataFrame([{'fold':number,**result['training']['tokenizer_offsets']} for number,result in sorted(fold_results.items())]),\n            'Konfigurasi': pd.DataFrame")
        elif role=='final_report':
            s=s.replace("        print(f'ZIP validasi A/B", "        display(sheets['E43 vs E41 per Trait'].round(4))\n        display(sheets['E43 vs E42 per Trait'].round(4))\n        display(sheets['E43 vs E41 per Fold'].round(4))\n        print(f'ZIP validasi A/B")
        c['source']=s
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
        new_cells.append(c)
    # Define and run offset validation BEFORE the token preview/BGE/CV stages.
    moved=[c for c in new_cells if c['metadata'].get('aes_multitrait_role') in ('trait_features','trait_structure')]
    ordered=[]
    for c in new_cells:
        role=c['metadata'].get('aes_multitrait_role')
        if role in ('trait_features','trait_structure'):continue
        if role=='token_preview':
            ordered.extend(moved)
            preflight=deepcopy(c);preflight['metadata']['aes_multitrait_role']='trait_offset_preflight'
            preflight['source']="""# Fail early before encoding/training if actual answer token IDs cannot be mapped.
if model_stage_ready('Preflight offset E43', ()):
    checked_tokenizer = tokenizer(cfg, 'roberta')
    offset_audit = validate_development_offsets(bundle.texts, manifest['development'], checked_tokenizer)
    dump(output / 'tokenizer_offsets.json', offset_audit)
    display(pd.DataFrame([offset_audit]))
    print('Offset seluruh development cocok dengan ID tokenizer encoder. Siap lanjut encoding dan CV.')
"""
            ordered.append(preflight)
        ordered.append(c)
    n['cells']=ordered
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(n['cells']):
        c['source']=c['source'].replace(MARKER,fp);c['id']=f'reset-e43-{i}'
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E43_S3_PerTrait_EMA_RubricAttention'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in [BASE.parent,GROUP/'notebooks']:(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())
    (GROUP/'src'/'reset_e43_trait_modules.py').write_text(helpers)

if __name__=='__main__':build()
