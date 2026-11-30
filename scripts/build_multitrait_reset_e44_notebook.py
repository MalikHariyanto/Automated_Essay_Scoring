"""Build E44 organization-path ablation from the immutable E43 notebook."""
import hashlib
import json
from pathlib import Path
from build_multitrait_reset_e43_notebook import ROOT, GROUP, BASE, NAME as SOURCE_NAME
from build_multitrait_reset_e29_notebook import snapshot, replace
NAME='AES_Reset_E44_S3_Tanpa_Jalur_Organisasi_GPU.ipynb'
MARKER='__RESET_E44_CODE_SHA256__'

def build():
    base=BASE.parent/SOURCE_NAME; raw=base.read_bytes(); n=json.loads(raw)
    old=n['metadata']['aes_standalone']['code_sha256']
    ref=json.loads((GROUP/'output/checkpoints/E43.json').read_text())
    for c in n['cells']:
        role=c['metadata'].get('aes_multitrait_role'); s=c['source'].replace(old,MARKER)
        if role not in ('rubric_settings','rubric_validation','rubric_bge_execute'):
            s=s.replace('E43','E44').replace('e43','e44')
        if c is n['cells'][0]:
            s='''# E44 · Ablasi jalur tambahan organisasi dari E43

Hipotesis lokal: tambahan sentence BiGRU organisasi mungkin mengganggu generalisasi.
Hanya jalur tambahan itu dinonaktifkan dan dibekukan. Head organisasi asli, rubrik,
encoder bersama dan attention antartrait tetap dilatih. Tiga jalur tambahan lain
(Isi masked mean, Kebahasaan8fitur, Mekanik10fitur) tetap seperti E43.
Tidak menggabungkan prediksi run lama. Model mulai lagi dari pretrained.

LR encoder5e-6, modul lama1e-4, rubrik/jalurbaru3e-5; CE0, MSE/EMA/split/seed tetap.
Parameter tambahan terdaftar126016, aktif53888;72128parameter organisasi dibekukan.
Dropout nol organisasi tetap mengonsumsi undian RNG yang sama bentuknya dengan E43.
Lima fold seed45–49,25epoch/patience5. Tanpa HPO/refit/test. GPU CUDA T4/L4;
T4 dianjurkan agar pembanding E43 lebih sepadan, GPU aktual selalu dicatat.
Run all, hubungkan Drive, unggah dataset sama dan Rubrik_AES_Guru_E35.xlsx.
Preflight offset seluruh development dan kesamaan ID tokenizer tetap diperiksa.

Diagnostik baru: norma residual dibanding hidden sebelum residual, pada validasi
checkpoint B yang sudah dievaluasi; bukan bukti kausal atau target optimasi.
ZIP Hasil_AES_Reset_E44_Validasi_04_05.zip berisi Excel04/05+manifest,
termasuk Aktivasi Residual B, Diagnostik Jalur B, scaler training-only dan pembanding E43.
Tidak ada klaim resep optimum atau perbaikan sebelum hasil GPU tersedia.
Ablasi merupakan keputusan eksperimen lokal; bukti konstruk/literatur E43 tetap,
belum semua rincian modul terverifikasi memenuhi filter paper pengguna.
'''
        elif role=='prepare':
            s=s.replace("'trait_specific_paths': 'mean_sentence_gru_surface_v1'", "'trait_specific_paths': 'mean_surface_org_disabled_v1', 'organization_path_enabled': False")
            refs=f"E43_REFERENCE = {snapshot('E43')!r}\nE43_FOLD_REFERENCE = {[v for v in ref['tables']['Pilihan Checkpoint'] if v['pilihan']=='B']!r}\n"
            s=s.replace('output = run_folder(cfg, bundle)',refs+'output = run_folder(cfg, bundle)')
        elif role=='trait_module_class':
            s=s.replace('    def forward(self, name, hidden, structure, surface, n_essays):', '''        for module in (self.org_input,self.org_gru,self.org_output):
            module.requires_grad_(False)

    def forward(self, name, hidden, structure, surface, n_essays):''')
            start=s.index("        if name=='organisasi':")
            end=s.index("        if name=='kebahasaan':",start)
            s=s[:start]+'''        if name=='organisasi':
            # Preserve the explicit E43 dropout RNG draw, without executing the frozen GRU.
            with torch.autocast(device_type=hidden.device.type,enabled=False):
                return self.dropout(torch.zeros((n_essays,64),device=hidden.device,dtype=torch.float32))
'''+s[end:]
            s=s.replace("{'trait':name,'residual_norm':", "{'trait':name,'active':name!='organisasi','residual_norm':")
        elif role=='definition:SingleScoreModel':
            anchor='        if extra_state is not None:\n            state = state + extra_state.to(state.dtype)'
            audit='''        if extra_state is not None:
            capture = getattr(self,'_residual_capture',None)
            if capture is not None:
                with torch.no_grad():
                    base = state.detach().float().norm(dim=1)
                    extra = extra_state.detach().float().norm(dim=1)
                    capture.setdefault(index,[]).append((base.cpu(),extra.cpu()))
            state = state + extra_state.to(state.dtype)'''
            s=replace(s,{anchor:audit})
            # Methods belong to the head class that owns trait_state, independent of head constructor.
            pos=s.index('    def trait_state(')
            s=s[:pos]+'''    def begin_residual_capture(self):
        self._residual_capture = {}

    def end_residual_capture(self):
        capture = self._residual_capture
        self._residual_capture = None
        rows = []
        for index,(name,*_) in enumerate(TRAITS):
            pairs = capture.get(index,[])
            if not pairs: raise ValueError('Tidak ada aktivasi residual validasi.')
            base = torch.cat([a for a,b in pairs]); extra = torch.cat([b for a,b in pairs])
            valid = base>0; ratio = extra[valid]/base[valid]
            rows.append({'trait':name,'active':name!='organisasi','n':len(base),
                'hidden_l2_mean':float(base.mean()),'residual_l2_mean':float(extra.mean()),
                'ratio_valid_n':int(valid.sum()),'zero_hidden_n':int((~valid).sum()),
                'ratio_l2_mean':float(ratio.mean()) if len(ratio) else None,
                'ratio_l2_std':float(ratio.std(unbiased=False)) if len(ratio) else None,
                'ratio_l2_max':float(ratio.max()) if len(ratio) else None})
        return rows

'''+s[pos:]
        elif role=='architecture':
            s="""display(pd.DataFrame([
    ['RoBERTa ScalarMix','4 layer per trait; CLS dan attention E43 tetap'],
    ['BGE-M3 frozen','1024 → proyeksi256 + LayerNorm'],
    ['Head independen','concat1024 → hidden64 → kategori4/2/2/2 → expected score'],
    ['Isi tambahan','Masked mean token jawaban → residual64; aktif'],
    ['Organisasi tambahan','Sentence BiGRU dinonaktifkan/dibekukan; head asli tetap aktif'],
    ['Kebahasaan tambahan','8 fitur →32→64; aktif'],
    ['Mekanik tambahan','10 fitur →32→64; aktif'],
    ['Parameter jalur tambahan','126016 terdaftar;53888 aktif;72128 dibekukan'],
    ['Optimasi','MSE berbobot; CE0; EMA; checkpoint A/B sama E43'],
],columns=['Komponen','Rancangan E44']))
"""
        elif role=='definition:fit':
            s=s.replace('sum(p.numel() for p in model.trait_modules.parameters())','sum(p.numel() for p in model.trait_modules.parameters() if p.requires_grad)')
            s=s.replace('parameter baru:', 'parameter tambahan aktif:')
        elif role=='fold_helpers':
            s=s.replace('        fitted_valid = predictions_array(engine.predict(validation), validation)', '''        model.head.begin_residual_capture()
        fitted_valid = predictions_array(engine.predict(validation), validation)
        info['residual_activations_B'] = model.head.end_residual_capture()
        if any(row['n']!=len(validation) for row in info['residual_activations_B']):
            raise ValueError('Cakupan diagnostik residual berbeda dari validasi.')''')
        elif role=='validation_report':
            s=s.replace("('E42', E42_REFERENCE, E42_FOLD_REFERENCE)]", "('E42', E42_REFERENCE, E42_FOLD_REFERENCE), ('E43', E43_REFERENCE, E43_FOLD_REFERENCE)]")
            s=s.replace("            'Diagnostik Jalur B':", "            'Aktivasi Residual B': pd.DataFrame([{'fold':number,**row} for number,result in sorted(fold_results.items()) for row in result['training']['residual_activations_B']]),\n            'Diagnostik Jalur B':")
        elif role=='final_report':
            s=s.replace("        display(sheets['E44 vs E41 per Trait'].round(4))", "        display(sheets['E44 vs E43 per Trait'].round(4))\n        display(sheets['Aktivasi Residual B'].round(4))\n        display(sheets['E44 vs E41 per Trait'].round(4))")
        c['source']=s
        if c['cell_type']=='code': c['outputs']=[]; c['execution_count']=None
    fp=hashlib.sha256('\n'.join(c['source'] for c in n['cells'] if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(n['cells']):
        c['source']=c['source'].replace(MARKER,fp);c['id']=f'reset-e44-{i}'
        if c['cell_type']=='code':compile(c['source'],c['id'],'exec')
    n['metadata']['colab']['name']=NAME
    n['metadata']['aes_standalone']={'code_sha256':fp,'base':base.relative_to(ROOT).as_posix(),'base_sha256':hashlib.sha256(raw).hexdigest(),'experiment':'Reset_E44_Organization_Path_Ablation'}
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in (BASE.parent,GROUP/'notebooks'):(folder/NAME).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())

if __name__=='__main__':build()
