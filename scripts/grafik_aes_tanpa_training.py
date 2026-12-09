"""Generate publication charts from saved AES Excel reports. No model imports or inference."""
from pathlib import Path
import io, json, hashlib, zipfile, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS=('S1','S2','S3')
TRAITS=('Isi','Organisasi','Kebahasaan','Mekanik')
COLORS={'S1':'#477C9C','S2':'#D09444','S3':'#317C67'}
EXPECTED_CODE='fa7f6245b26e59627a7bd6f0bbf1add77fd4c47fd231709d256f0e4968a88b98'
EXPECTED_DATA='9889f3e4046a87af89a2477648016fbf1ccb41051054cde45e55b152d4b341ad'


def read_reports(source):
    """Read only .xlsx members, never extract checkpoints/cache or student text."""
    source=Path(source)
    if not source.exists():raise FileNotFoundError('Folder/ZIP hasil tidak ditemukan: '+str(source))
    if source.is_dir():
        members=[(str(p.relative_to(source)),p.read_bytes()) for p in source.rglob('*.xlsx')]
    elif source.suffix.lower()=='.zip':
        with zipfile.ZipFile(source) as z:
            members=[]
            for n in z.namelist():
                if n.lower().endswith('.xlsx'):
                    if z.getinfo(n).file_size>32*1024*1024:raise ValueError('Excel terlalu besar: '+Path(n).name)
                    members.append((n,z.read(n)))
    else:raise ValueError('SUMBER harus folder run atau satu ZIP hasil lengkap.')
    return parse_members(members)


def parse_members(members):
    summary=None; histories={}; evaluations=[]; evidence=[]
    for name,data in members:
        x=pd.ExcelFile(io.BytesIO(data),engine='openpyxl');sheets=set(x.sheet_names)
        evidence.append({'file':Path(name).name,'sha256':hashlib.sha256(data).hexdigest()})
        if {'Ringkasan','Skenario','Metrik per Trait','Ringkasan Pelatihan'}<=sheets:
            candidate={n:pd.read_excel(x,n) for n in ['Ringkasan','Metrik per Trait','Ringkasan Pelatihan','Benar dan Salah']}
            if summary is not None and not candidate['Ringkasan'].equals(summary['Ringkasan']):raise ValueError('Ditemukan ringkasan run berbeda.')
            summary=candidate
        elif {'Riwayat CV','Riwayat Refit','Konfigurasi Lengkap'}<=sheets:
            cfg=dict(pd.read_excel(x,'Konfigurasi Lengkap').itertuples(index=False,name=None))
            scenario=cfg.get('scenario')
            if scenario not in SCENARIOS:continue
            if cfg.get('dataset_sha256')!=EXPECTED_DATA or int(cfg.get('architecture_variant',-1))!=2:raise ValueError('Laporan bukan dataset/arsitektur Kode 2 yang diperiksa.')
            if scenario=='S3' and cfg.get('s3_fusion')!='concat_plus_residual_lmf':raise ValueError('S3 bukan residual LMF.')
            candidate={n:pd.read_excel(x,n) for n in ['Riwayat CV','Riwayat Refit','Ringkasan Pelatihan','Riwayat Uji']}
            if scenario in histories and not histories[scenario]['Riwayat CV'].equals(candidate['Riwayat CV']):raise ValueError('Riwayat ganda berbeda: '+scenario)
            histories[scenario]=candidate
        elif {'Metrik per Trait','Prediksi Uji','Semua Jawaban'}<=sheets:
            # Numeric-only columns: original student texts/identities are never loaded.
            keep=['Tahap']+[t.lower()+suffix for t in TRAITS for suffix in ['_guru','_prediksi','_kategori']]
            evaluations.append({'metrics':pd.read_excel(x,'Metrik per Trait'),
                                'scores':pd.read_excel(x,'Semua Jawaban',usecols=keep)})
    if summary is None:raise ValueError('Ringkasan_Penelitian.xlsx belum ditemukan.')
    if set(histories)!=set(SCENARIOS):raise ValueError('Perlu tiga file 05_Riwayat_Pelatihan.xlsx (S1,S2,S3).')
    mapped={}
    for e in evaluations:
        match=[]
        for scenario in SCENARIOS:
            ref=summary['Metrik per Trait'];ref=ref[(ref.Skenario==scenario)&(ref.Tahap=='Uji')]
            got=e['metrics'];got=got[got.Tahap=='Uji']
            if len(ref)==4 and len(got)==4 and np.allclose(ref.set_index('Trait').loc[list(TRAITS),'QWK'],got.set_index('Trait').loc[list(TRAITS),'QWK'],atol=1e-12,rtol=0):match.append(scenario)
        if len(match)!=1:raise ValueError('Excel04 tidak dapat dipasangkan secara unik dengan ringkasan.')
        scenario=match[0]
        if scenario in mapped and not mapped[scenario].equals(e['scores']):raise ValueError('Excel04 ganda berbeda: '+scenario)
        mapped[scenario]=e['scores']
    for scenario in SCENARIOS:
        h=histories[scenario];cv=h['Riwayat CV'];expected=summary['Ringkasan Pelatihan'];expected=expected[(expected.Skenario==scenario)&(expected.Tahap=='CV')].set_index('Fold')
        if set(cv.Fold)!=set(range(1,6)):raise ValueError('Lima fold belum lengkap: '+scenario)
        for fold,g in cv.groupby('Fold'):
            best=int(g.loc[g['RMSE normalisasi validasi EMA'].idxmin(),'Epoch'])
            if best!=int(expected.loc[fold,'Best epoch']):raise ValueError('Best epoch riwayat dan ringkasan berbeda.')
        refit=summary['Ringkasan Pelatihan'];refit=refit[(refit.Skenario==scenario)&(refit.Tahap=='Refit')]
        if len(h['Riwayat Refit'])!=int(refit.iloc[0]['Epoch refit']):raise ValueError('Epoch refit berbeda dengan ringkasan.')
    return {'summary':summary,'histories':histories,'scores':mapped,'inputs':evidence}


def make_figures(reports,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);(out/'data_grafik').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':13,'axes.titlesize':15,'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'grid.linestyle':':','savefig.facecolor':'white'})
    catalog=[]
    def save(fig,name,description,frame=None):
        fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
        fig.savefig(out/(name+'.svg'),bbox_inches='tight')
        plt.close(fig)
        if frame is not None:frame.to_csv(out/'data_grafik'/(name+'.csv'),index=False)
        catalog.append({'nama':name+'.png','isi':description,'svg':name+'.svg'})
    for scenario in SCENARIOS:
        cv=reports['histories'][scenario]['Riwayat CV'];fig,axes=plt.subplots(3,2,figsize=(8.6,8.4),layout='constrained')
        for fold,ax in zip(range(1,6),axes.flat):
            g=cv[cv.Fold==fold].sort_values('Epoch');best=int(g.loc[g['RMSE normalisasi validasi EMA'].idxmin(),'Epoch'])
            ax.plot(g.Epoch,g['RMSE normalisasi latih online'],color='#477C9C',marker='o',ms=3,label='Latih online')
            ax.plot(g.Epoch,g['RMSE normalisasi validasi EMA'],color='#B87930',marker='s',ms=3,label='Validasi EMA')
            ax.axvline(best,color='#697369',ls='--',lw=1);ax.set_title(f'Fold {fold} · epoch terpilih {best}');ax.set_xlabel('Epoch');ax.set_ylabel('RMSE normalisasi');ax.set_ylim(bottom=0)
            ax.set_xticks(range(1,int(g.Epoch.max())+1,2))
        axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();axes.flat[-1].legend(handles,labels,loc='center',frameon=False)
        save(fig,f'Kurva_CV_{scenario}_Lima_Fold','RMSE latih online dan validasi EMA; garis putus-putus best epoch. Tidak dirata-ratakan lintas epoch yang tidak lengkap.',cv[['Fold','Epoch','Loss MSE 4 trait','RMSE normalisasi latih online','RMSE normalisasi validasi EMA']])
    fig,axes=plt.subplots(3,1,figsize=(7.8,7.6),layout='constrained');loss_rows=[]
    for scenario,ax in zip(SCENARIOS,axes):
        cv=reports['histories'][scenario]['Riwayat CV']
        for fold,g in cv.groupby('Fold'):
            ax.plot(g.Epoch,g['Loss MSE 4 trait'],marker='o',ms=3,label=f'Fold {int(fold)}')
        ax.set_title(scenario);ax.set_xlabel('Epoch');ax.set_ylabel('MSE latih online');ax.set_ylim(bottom=0)
        g=cv[['Fold','Epoch','Loss MSE 4 trait']].copy();g.insert(0,'Skenario',scenario);loss_rows.append(g)
    axes[0].legend(ncol=3,frameon=False)
    save(fig,'Loss_MSE_CV_S1_S2_S3','Loss latih online empat target ternormalisasi, kelima fold. Tidak mengada-adakan loss validasi.',pd.concat(loss_rows))
    fig,axes=plt.subplots(3,1,figsize=(7.8,7.6),layout='constrained');refit_rows=[]
    for scenario,ax in zip(SCENARIOS,axes):
        g=reports['histories'][scenario]['Riwayat Refit'];ax.plot(g.Epoch,g['RMSE normalisasi latih online'],color=COLORS[scenario],marker='o');ax.set_title(f'{scenario} · refit {len(g)} epoch');ax.set_xlabel('Epoch');ax.set_ylabel('RMSE latih online');ax.set_xticks(g.Epoch);ax.set_ylim(bottom=0)
        gg=g[['Epoch','Loss MSE 4 trait','RMSE normalisasi latih online']].copy();gg.insert(0,'Skenario',scenario);refit_rows.append(gg)
    save(fig,'Kurva_Refit_S1_S2_S3','Refit memakai development penuh; tidak ada kurva validasi atau TEST per epoch.',pd.concat(refit_rows))
    metrics=reports['summary']['Metrik per Trait'];test=metrics[metrics.Tahap=='Uji'];x=np.arange(4)
    fig,ax=plt.subplots(figsize=(8.4,4.4),layout='constrained')
    for i,scenario in enumerate(SCENARIOS):
        values=test[test.Skenario==scenario].set_index('Trait').loc[list(TRAITS),'QWK'].values
        ax.bar(x+(i-1)*.23,values,width=.23,color=COLORS[scenario],label=scenario)
    ax.set_xticks(x,TRAITS);ax.set_ylabel('QWK pada data uji');ax.set_ylim(0,1);ax.legend(ncol=3,frameon=False)
    save(fig,'QWK_Uji_Per_Trait_S1_S2_S3','QWK masing-masing trait pada 560 jawaban uji; bukan QWK skor total.',test[['Skenario','Trait','QWK']])
    macro=reports['summary']['Ringkasan'];macro=macro[macro.Tahap=='Uji'].set_index('Skenario')
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.4),layout='constrained')
    for metric,ax in zip(['RMSE (poin)','Pearson','QWK','Gwet AC2'],axes.flat):
        values=macro.loc[list(SCENARIOS),metric];ax.bar(SCENARIOS,values,color=[COLORS[s] for s in SCENARIOS],width=.6);ax.set_title(metric+(' (lebih rendah lebih baik)' if metric.startswith('RMSE') else ''));ax.set_ylim(0, .4 if metric.startswith('RMSE') else 1)
        for i,v in enumerate(values):ax.text(i,v+.01,f'{v:.3f}',ha='center',fontsize=11)
    save(fig,'Perbandingan_Metrik_Uji_Makro','Rata-rata aritmetika empat metrik per trait; satuan setiap panel berbeda.',macro.reset_index()[['Skenario','RMSE (poin)','Pearson','QWK','Gwet AC2']])
    if set(reports['scores'])==set(SCENARIOS):
        scores=reports['scores']['S3'];actual_test=scores[scores.Tahap=='Uji'];dev=scores[scores.Tahap=='Validasi gabungan (OOF)']
        if len(actual_test)!=560 or len(dev)!=2130:raise ValueError('Ukuran OOF/TEST tidak cocok dengan run final.')
        hist_rows=[];fig,axes=plt.subplots(2,2,figsize=(8.4,6.6),layout='constrained')
        for trait,ax in zip(TRAITS,axes.flat):
            key=trait.lower();cats=np.arange(5 if trait=='Isi' else 3)
            for frame,stage,shift,color in [(dev,'Development',-.18,'#477C9C'),(actual_test,'Uji',.18,'#D09444')]:
                counts=frame[key+'_guru'].value_counts().reindex(cats,fill_value=0);values=counts/len(frame)*100;ax.bar(cats+shift,values,width=.36,label=stage,color=color)
                hist_rows.extend({'Trait':trait,'Tahap':stage,'Kategori':int(c),'Jumlah':int(counts.loc[c]),'Persentase':float(values.loc[c])} for c in cats)
            ax.set_title(trait);ax.set_xlabel('Skor acuan');ax.set_ylabel('Jawaban (%)');ax.set_xticks(cats);ax.set_ylim(0,100)
        axes.flat[0].legend(frameon=False);save(fig,'Distribusi_Skor_Acuan_Development_Uji','Proporsi kategori dari partisi berbeda; 2130 development dan 560 uji.',pd.DataFrame(hist_rows))
        fig,axes=plt.subplots(2,2,figsize=(8.4,7),layout='constrained');conf_rows=[]
        for trait,ax in zip(TRAITS,axes.flat):
            key=trait.lower();cats=np.arange(5 if trait=='Isi' else 3);matrix=np.zeros((len(cats),len(cats)),int)
            for a,p in zip(actual_test[key+'_guru'],actual_test[key+'_kategori']):matrix[int(a),int(p)]+=1
            assert matrix.sum()==560
            ax.imshow(matrix,cmap='Blues',vmin=0,vmax=560);ax.grid(False);ax.set_title(trait);ax.set_xlabel('Kategori prediksi');ax.set_ylabel('Skor acuan');ax.set_xticks(cats);ax.set_yticks(cats)
            for i in cats:
                for j in cats:
                    ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>280 else '#152F40',fontsize=12)
                    conf_rows.append({'Trait':trait,'Guru':int(i),'Prediksi':int(j),'Jumlah':int(matrix[i,j])})
        save(fig,'Matriks_Kesalahan_S3_Uji','Jumlah jawaban per sel; kategori nol tetap ditampilkan; skala warna sama (0–560).',pd.DataFrame(conf_rows))
        fig,axes=plt.subplots(2,2,figsize=(8.4,6.6),layout='constrained');rows=[]
        for trait,ax in zip(TRAITS,axes.flat):
            key=trait.lower();cats=np.arange(5 if trait=='Isi' else 3)
            for suffix,label,shift,color in [('_guru','Acuan',-.18,'#477C9C'),('_kategori','Prediksi S3',.18,'#317C67')]:
                counts=actual_test[key+suffix].value_counts().reindex(cats,fill_value=0);ax.bar(cats+shift,counts,width=.36,label=label,color=color)
                rows.extend({'Trait':trait,'Sumber':label,'Kategori':int(c),'Jumlah':int(counts.loc[c])} for c in cats)
            ax.set_title(trait);ax.set_xlabel('Kategori');ax.set_ylabel('Jumlah jawaban');ax.set_xticks(cats);ax.set_ylim(0,560)
        axes.flat[0].legend(frameon=False);save(fig,'Distribusi_Acuan_dan_Prediksi_S3_Uji','Perbandingan marginal kategori; tidak menafsirkan AC2 sebagai akurasi.',pd.DataFrame(rows))
    (out/'Daftar_Gambar.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))
    (out/'Sumber_Grafik.json').write_text(json.dumps({'code_sha256':EXPECTED_CODE,'dataset_sha256':EXPECTED_DATA,'inputs':reports['inputs'],'catatan':'Grafik dari laporan tersimpan. Tidak ada training, inferensi, atau pemilihan ulang model.'},indent=2))
    print(f'Selesai: {len(catalog)} grafik PNG+SVG. Tidak ada training/model yang dijalankan.')
    return catalog

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source');parser.add_argument('output');args=parser.parse_args()
    make_figures(read_reports(args.source),args.output)
