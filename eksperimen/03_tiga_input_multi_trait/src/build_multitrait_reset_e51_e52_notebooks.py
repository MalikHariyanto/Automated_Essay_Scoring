"""Two single-recipe experiments using E48 architecture and E50 four-trait selection."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];GROUP=ROOT/'eksperimen/03_tiga_input_multi_trait'
NAMES={51:'AES_Reset_E51_S3_Weighted_Gated_Concat_GPU.ipynb',52:'AES_Reset_E52_S3_Subtotal_Consistency_GPU.ipynb'}

def build(number):
    run=f'E{number}';low=run.lower();marker=f'__{run}_CODE_SHA256__'
    path=ROOT/'notebooks/multitrait_reset/AES_Reset_E50_S3_WeightedMSE_QWK_PerTrait_GPU.ipynb'
    n=json.loads(path.read_text());old=n['metadata']['aes_standalone']['code_sha256'];cells=[]
    for c in n['cells']:
        role=c['metadata'].get('aes_multitrait_role','');s=''.join(c['source']).replace(old,marker).replace('E50',run).replace('e50',low)
        if role.startswith('cv_E50') and role!='cv_E50_00_control':continue
        if c is n['cells'][0]:
            s=f'''# {run} · {'Weighted / gated concatenation' if number==51 else 'Konsistensi subtotal dan empat trait'}

Satu konfigurasi per Runall:5CVbaru+1refit/test,bukan sweep/kontrol+beberapa kandidat.
Dataset2690sumber/2688valid,split2148/540 samaE48/E50.GitHubinputotomatis.
Student/LR/WD/warmup/EMA mengikuti kontrolE48;checkpoint maksimumQWK4,tieNRMSE4
seperti KONTROL E50. Rasio Org1,2/Lang1/Mech1,bukan rasio1,5pemenangE50.
Perbandingan utama terhadapkontrolE50;perbandinganE48juga berubahaturancheckpoint.
TanpaLLM,cosine,HPObaru,thresholdkalibrasi atauperubahanlabel.
Testlama sudahditinjau:hasil berikut eksploratif;OOFselectionbukanvalidasiindependen.
Tidakmenjanjikan seluruhmetrik naik. Angka/dimensirancangan baru adaptasilokal;
filterpaperinti5tahun/Q1–Q3/SINTA1–2 belumterverifikasiuntukrumusbaruini.
'''
            s+=('''
FUSION_MODE='weighted' atau'gated'. HanyaSATUmodeperrun;ubahmode laluRunall
untukrunkedua padafolderidentitasberbeda,tidakmenggabungprediksi.
Weighted:dua bobotglobalsoftmax;gated:Linear1024→2softmaxbergantungjawaban,
routersharedempattrait.Keluaran concat(2alphaR*r768,2alphaB*b256).
Logitawalnol→alpha0,5→identikconcatawal;kapasitashead/lama tetap1024.
RNGinisialisasistudentlama dipertahankan. Weighted2param;gated2050param.
LRfusion1e-4;diagnostikbobotvalidasidisimpan;normabobotbukanbuktikausal.
''' if number==51 else '''
Headsubtotal tetap dilatih denganlosslamaλ0,50. Tambahλ0,10×consistencyMSE
antara headsubtotalnormalized danjumlahprediksitraitnormalized:
subtotal_sum_normalized=(3*pIsi+pOrg+pLang+pMech)/6.
Tidakmembandingkan skala1–4langsungdengan0–1.Guru hanya targetMSE;consistency
memakaiprediksistudentdanmengalirkangradienkedua jalur. Losslama yangsudah
ternormalisasi(1+λsubtotal) dipertahankan,ditambah0,10consistency.
Hipotesis:couplingeksplisitmembuatheadsubtotalmembantupertrait;risikopenalti
berlebihan/representasikompromi tetapada.TidakmengklaimpenyebabkegagalanE50
sudahdibuktikan.AcuankonseptualrelasiskoringmultitraitProTACT/Wang2025,
bukanrumuslossyangdisalindaripaper;λ0,10pilotlokal.
''')
        elif role=='e50_settings':
            if number==51:s+="\nFUSION_MODE = 'weighted'  # pilih weighted ATAU gated; satu mode per run\n"
            else:s+='\nCONSISTENCY_WEIGHT = 0.10  # pilot lokal, ditetapkan sebelum test\n'
        elif role=='e41_architecture_support' and number==51:
            s=s.replace('            fusion = torch.cat([self.roberta_norm(cls), projected], dim=1)', '            r = self.roberta_norm(cls)\n            fusion = self.fusion_operator(r,projected)')
        elif role=='joint_models' and number==51:
            s=s.replace('        if not cfg[\'fusion_layer_norm\']:', '''        with torch.random.fork_rng(devices=[]):
            self.fusion_operator = EncoderConcat(cfg['fusion_mode'])
        if not cfg['fusion_layer_norm']:''')
            helper='''class EncoderConcat(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ('weighted','gated'):raise ValueError('Pilih weighted atau gated.')
        self.mode=mode
        if mode=='weighted':self.logits=nn.Parameter(torch.zeros(2))
        else:
            self.router=nn.Linear(1024,2)
            nn.init.zeros_(self.router.weight);nn.init.zeros_(self.router.bias)
        self.capture=False;self.observations=[]
    def forward(self,r,b):
        if self.mode=='weighted':alpha=self.logits.softmax(0).expand(len(r),-1)
        else:alpha=self.router(torch.cat([r,b],dim=1)).softmax(1)
        if self.capture:self.observations.append(alpha.detach().float().cpu())
        return torch.cat([2*alpha[:,:1]*r,2*alpha[:,1:]*b],dim=1)
    def report(self):
        a=torch.cat(self.observations) if self.observations else None
        if a is None:raise ValueError('Tidakadaobservasifusion.')
        return {'mode':self.mode,'n_trait_vectors':len(a),'alpha_R_mean':float(a[:,0].mean()),
                'alpha_R_std':float(a[:,0].std(unbiased=False)),'alpha_R_min':float(a[:,0].min()),'alpha_R_max':float(a[:,0].max())}

'''
            s=helper+s
        elif role=='e50_runtime':
            # Replace recipe family with exactly one recipe (both codes use control class weights).
            tree=ast.parse(s);node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==f'{low}_recipes')
            extra="'fusion_mode':FUSION_MODE," if number==51 else "'consistency_weight':CONSISTENCY_WEIGHT,"
            fn=f'''def {low}_recipes(base):
    global {run}_NAMES
    {run}_NAMES=[{run!r}+{'"_"+FUSION_MODE' if number==51 else '"_consistency"'}]
    return [{{**base,'scenario':'S3','candidate':{run!r}+{'"_"+FUSION_MODE' if number==51 else '"_consistency"'},
        'class_loss_ratios':[1.2,1.,1.],{extra}'selection_criterion':{run}_CRITERION,
        'source_note':'E48 architecture/E50 control criterion; local single-recipe pilot'}}]
'''
            s=s.replace(ast.get_source_segment(s,node),fn)
            if number==51:
                s=s.replace('    final = {k: v.detach().cpu().clone()', '''    if validation is not None:
        ema.model.fusion_operator.capture=True
        evaluation.predict(validation)
        fusion_audit=ema.model.fusion_operator.report()
        ema.model.fusion_operator.capture=False
        ema.model.fusion_operator.observations=[]
    else:fusion_audit={'mode':cfg['fusion_mode'],'stage':'refit; no validation audit'}
    final = {k: v.detach().cpu().clone()''')
                s=s.replace("'ema_updates': ema.updates, 'inference_weights'", "'fusion_audit':fusion_audit,'ema_updates': ema.updates, 'inference_weights'")
                s=s.replace("'Split':pd.DataFrame", "'Audit Fusion':pd.DataFrame([{'candidate':r['cfg']['candidate'],'fold':f['fold'],**f['info']['fusion_audit']} for r in results for f in r['folds']]),\n        'Split':pd.DataFrame")
            else:
                s=s.replace('    return (trait_loss + ratio * subtotal_loss) / (1 + ratio), trait_loss, subtotal_loss', '''    if cfg['consistency_weight']<0 or not math.isfinite(cfg['consistency_weight']):raise ValueError('Bobotconsistencytidaksah.')
    derived=(prediction[:,:4].float()*prediction.new_tensor([3.,1.,1.,1.])).sum(1)/6.
    consistency=(prediction[:,4].float()-derived).square().mean()
    return (trait_loss+ratio*subtotal_loss)/(1+ratio)+cfg['consistency_weight']*consistency,trait_loss,subtotal_loss''')
                s=s.replace("'subtotal_loss': sums[2] / len(training),", "'subtotal_loss': sums[2] / len(training),\n               'consistency_contribution':sums[0]/len(training)-(sums[1]/len(training)+cfg['total_loss_weight']*sums[2]/len(training))/(1+cfg['total_loss_weight']),")
        elif role=='prepare_e50':
            s=s.replace('15 fit CV baru + 1 refit terpilih; kontrol memakai kriteria '+run+' yang sama.', '5 fit CV baru + 1 refit; satu konfigurasi baru, bukan pencarian beberapa kandidat.')
            s=s.replace('recipes = '+low+'_recipes(BASE_CFG)', ('if FUSION_MODE not in ("weighted","gated"):raise ValueError("Modefusiontidaksah")\n' if number==51 else 'if not math.isfinite(CONSISTENCY_WEIGHT) or CONSISTENCY_WEIGHT<0:raise ValueError("Bobotconsistencytidaksah")\n')+'recipes = '+low+'_recipes(BASE_CFG)')
        elif role.startswith('cv_E50'):
            start=s.index('recipe =');end=s.index('\nresult =',start);s='recipe = recipes[0]'+s[end:]
        if c['cell_type']=='markdown' and s.startswith('## Provenance'):
            s=f'''## Provenance dan batas

Arsitektur/LR/WD/warmup/EMA dari kontrolE48; seleksiQWK4 mengikuti kontrolE50.
Satu resep baru perrun,bukan penggabunganpemenangtest. Metodefusiondariinventaris
penulis dan lossconsistencymerupakanadaptasilokal;rumus/dimensi/koefisienbelum
terverifikasi sebagai resep paperAESmulti-trait5tahun/Q1–Q3/SINTA1–2.
Jangan mengklaim angka baruhasilBayesian atau perbaikanmetriksebelumrunGPU.
E50weightedratio1,5 tidakdiadopsi;rasioOrg1,2/Lang1/Mech1 tetapkontrol.
HasilTESTlama eksploratif;tetaplaporkansemuatrait,minorityrecall dan4metrik.
'''
        if c['cell_type']=='markdown' and s.strip()==f'### {run}_00_control':s=f'### {run} · satu konfigurasi baru'
        # Remove stale candidate-count claims throughout markdown, preserving code definitions.
        if c['cell_type']=='markdown' and c is not n['cells'][0]:
            s=s.replace('15 fit','5 fit').replace('ketiga kandidat','konfigurasi ini').replace('Tiga resep','Satu resep')
        c['source']=s.splitlines(keepends=True)
        if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None;compile(s,role,'exec')
        cells.append(c)
    n['cells']=cells
    fp=hashlib.sha256('\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code').encode()).hexdigest()
    for i,c in enumerate(cells):c['id']=f'{low}-{i:03}';c['source']=[v.replace(marker,fp) for v in c['source']]
    n['metadata']['aes_standalone']={'code_sha256':fp,'experiment':run,'parent_E50':old};n['metadata']['colab']['name']=NAMES[number]
    data=json.dumps(n,ensure_ascii=False,indent=1)+'\n'
    for folder in (ROOT/'notebooks/multitrait_reset',GROUP/'notebooks'):(folder/NAMES[number]).write_text(data)
    (GROUP/'src'/Path(__file__).name).write_text(Path(__file__).read_text())
if __name__=='__main__':
    build(51);build(52)
