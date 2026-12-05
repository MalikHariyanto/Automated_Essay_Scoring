"""Local GAT-AES-inspired residual; definitions embedded in the native notebook.

The author model is not copied/reproduced: E48 input, encoders and heads remain.
Only Org/Lang receive a learned two-layer trait-graph residual. No teacher labels.
"""
class DenseTraitGAT(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        if width % heads:raise ValueError('GAT width must be divisible by heads.')
        self.width,self.heads,self.depth=width,heads,width//heads
        self.weight=nn.Linear(width,width,bias=False)
        self.source=nn.Parameter(torch.empty(heads,self.depth))
        self.target=nn.Parameter(torch.empty(heads,self.depth))
        self.bias=nn.Parameter(torch.zeros(width))
        nn.init.xavier_uniform_(self.weight.weight)
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.target)
        self.last_entropy=None

    def forward(self, nodes):
        if nodes.ndim!=3 or nodes.shape[1:]!=(4,self.width):
            raise ValueError('Graph expects [batch,4 traits,64] without any gold scores.')
        # Incoming attention over source j for destination i, including self-loops.
        with torch.autocast(device_type=nodes.device.type,enabled=False):
            z=self.weight(nodes.float()).reshape(len(nodes),4,self.heads,self.depth)
            src=(z*self.source).sum(-1)
            dst=(z*self.target).sum(-1)
            scores=torch.nn.functional.leaky_relu(dst[:,:,None,:]+src[:,None,:,:],negative_slope=.2)
            attention=scores.softmax(dim=2)
            message=torch.einsum('bijh,bjhd->bihd',attention,z).reshape(len(nodes),4,self.width)
            result=message+self.bias
            self.last_entropy=float((-(attention.detach()*attention.detach().clamp_min(1e-12).log()).sum(2)).mean())
        return result.to(nodes.dtype)


class GraphResidualHeads(PromptAwareHeads):
    def __init__(self,base):
        nn.Module.__init__(self)
        # Preserve every old registered module name and initialization exactly.
        for name,module in base._modules.items():setattr(self,name,module)
        with torch.random.fork_rng(devices=[]):
            self.graph_layers=nn.ModuleList([DenseTraitGAT(heads=4),DenseTraitGAT(heads=1)])
            self.graph_residuals=nn.ModuleDict({name:nn.Linear(64,64,bias=False)
                for name in ('organisasi','kebahasaan')})
        for layer in self.graph_residuals.values():nn.init.zeros_(layer.weight)
        self.graph_diagnostics={}

    def finish(self,states,return_distribution=False):
        hidden=torch.stack(states,dim=1)
        # Unchanged E48 one-step relation branch.
        logits=hidden.float() @ hidden.float().transpose(1,2)/8
        diagonal=torch.eye(4,dtype=torch.bool,device=hidden.device)
        weights=logits.masked_fill(diagonal,float('-inf')).softmax(-1)
        updated=hidden+self.trait_residual(weights.to(hidden.dtype) @ hidden)
        graph=hidden
        for layer in self.graph_layers:graph=torch.relu(layer(graph))
        pieces=[]
        for i,(name,*_) in enumerate(TRAITS):
            if name in self.graph_residuals:
                delta=self.graph_residuals[name](graph[:,i])
                pieces.append(updated[:,i]+delta)
                self.graph_diagnostics['graph_'+name+'_contribution_RMS']=float(delta.detach().float().square().mean().sqrt())
            else:pieces.append(updated[:,i])
        self.graph_diagnostics.update({f'graph_layer_{i+1}_entropy':layer.last_entropy for i,layer in enumerate(self.graph_layers)})
        self.graph_diagnostics['graph_state_RMS']=float(graph.detach().float().square().mean().sqrt())
        updated=torch.stack(pieces,dim=1)
        category_logits=tuple(self.heads[name][3](updated[:,i]).float()
            for i,(name,*_) in enumerate(TRAITS))
        scores=[]
        for values in category_logits:
            positions=torch.linspace(0,1,values.shape[1],device=values.device)
            scores.append((values.softmax(-1)*positions).sum(-1))
        prediction=torch.stack(scores,dim=1)
        return (prediction,category_logits) if return_distribution else prediction


class GraphFusionJoint(FusionJoint):
    def __init__(self,roberta,cfg,rubric_vectors):
        super().__init__(roberta,cfg,rubric_vectors)
        self.head=GraphResidualHeads(self.head)


def make_joint_model(cfg,rubric_vectors=None):
    if cfg['scenario']!='S3' or cfg['candidate']!='RESEARCH_B_S3_Trait_GAT':
        raise ValueError('Exactly one research-B S3 recipe is supported.')
    return GraphFusionJoint(encoder(cfg,'roberta'),cfg,rubric_vectors)
