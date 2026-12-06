"""Readable scenario-specific additions for the three-scenario notebook."""
class SingleEncoderJoint(nn.Module):
    # Baseline E47: satu encoder, LayerNorm, MLP256, lima skor.
    def __init__(self,scenario,roberta,cfg):
        super().__init__();self.scenario,self.roberta=scenario,roberta
        width=768 if scenario=='S1' else 1024
        self.norm=nn.LayerNorm(width)
        self.head=nn.Sequential(nn.Linear(width,cfg['simple_hidden']),nn.GELU(),
            nn.Dropout(cfg['simple_dropout']),nn.Linear(cfg['simple_hidden'],5))
    def forward(self,windows=None,mapping=None,n_essays=None,bge=None,**unused):
        if self.scenario=='S1':
            hidden=self.roberta(**windows,return_dict=True).last_hidden_state
            features=mean_by_essay(hidden[:,0],mapping,n_essays)
        else:features=bge
        return self.head(self.norm(features)).sigmoid()

def make_joint_model(cfg,rubric_vectors):
    if cfg['scenario']=='S3':return FusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)
    roberta=encoder(cfg,'roberta') if cfg['scenario']=='S1' else None
    return SingleEncoderJoint(cfg['scenario'],roberta,cfg)

def joint_optimizer_groups(model,cfg):
    if cfg['scenario']=='S3':return e48_optimizer_groups(model,cfg)
    groups=[]
    for name,rate in [('roberta',cfg['encoder_lr']),('other',cfg['head_lr'])]:
        parameters=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('roberta.')==(name=='roberta')]
        if parameters:groups.append({'name':name,'params':parameters,'lr':rate})
    return groups

def configure_scenario(shared,scenario):
    cfg={**shared,'scenario':scenario,'candidate':scenario+'_fresh','new_parameters':0}
    if scenario in ['S1','S2']:
        cfg.update(encoder_lr=1.640743321580258e-5,head_lr=3.345252006826264e-5,
            weight_decay=.03,warmup_ratio=.10,simple_dropout=.30,simple_hidden=256,
            total_loss_weight=.25,organization_loss_ratio=1.0,dual_rubric=False,rubric_query_combination='not_used',roberta_rubric_pooling='not_used',parent_recipe='E47_Trial60_transfer')
    else:cfg.update(dual_rubric=True,new_parameters=196608,rubric_query_combination='concat_1792_to_64',parent_recipe='E48_dual_rubric_concat')
    return cfg

def save_dual_rubric_vectors(cfg,rubric,output,folder):
    # Hanya S3 memakai dua jalur rubrik. S1/S2 tetap baseline historis yang dilatih ulang.
    model=load_final_model(Path(output)/'refit',cfg,rubric).eval()
    with torch.no_grad():
        r=model.roberta(input_ids=model.roberta_rubric_ids,attention_mask=model.roberta_rubric_mask,return_dict=True).last_hidden_state[:,0].float()
        b=model.rubric_vectors.float();combined=[];qb=[];qr=[]
        for i,layer in enumerate(model.head.rubric_queries):
            combined.append(layer(torch.cat([b[i],r[i]],dim=-1)))
            qb.append(torch.nn.functional.linear(b[i],layer.weight[:,:1024],layer.bias))
            qr.append(torch.nn.functional.linear(r[i],layer.weight[:,1024:]))
    np.savez_compressed(Path(folder)/'rubric_dual_final.npz',bge=b.cpu().numpy(),roberta=r.cpu().numpy(),
        concatenated=torch.cat([b,r],dim=-1).cpu().numpy(),combined_query=torch.stack(combined).cpu().numpy(),
        bge_query=torch.stack(qb).cpu().numpy(),roberta_query=torch.stack(qr).cpu().numpy())
    dump(Path(folder)/'rubric_dual_final.json',{'scope':'S3 final EMA; not OOF','fusion':'concat1024+768=1792 then linear64',
        'roberta_trainable':True,'bge_frozen':True,'model_sha256':digest(Path(output)/'refit'/'model_final_refit.pt')})
    del model;release()

def comparison_reports(archives,folder):
    if set(archives)!={'S1','S2','S3'}:raise ValueError('Selesaikan S1, S2 dan S3 sebelum membuat laporan perbandingan.')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);macro=[];detail=[];counts=[]
    for scenario,archive in archives.items():
        path=Path(archive).parent/'04_Prediksi_dan_Evaluasi.xlsx'
        for sheet,target in [('Ringkasan Utama',macro),('Empat Metrik',detail),('Jumlah Prediksi Benar',counts)]:
            rows=pd.read_excel(path,sheet_name=sheet).to_dict('records')
            target.extend({'Skenario':scenario,**r} for r in rows)
    workbook=folder/'Perbandingan_S1_S2_S3.xlsx'
    write_workbook(workbook,{'Ringkasan':pd.DataFrame(macro),'Per Dimensi':pd.DataFrame(detail),'Benar Salah':pd.DataFrame(counts)})
    path=folder/'Perbandingan_S1_S2_S3.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:z.write(workbook,workbook.name)
    display(pd.DataFrame(macro).round(6).fillna('NA'))
    return path
