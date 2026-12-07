# Jalankan setelah cell training aktif selesai/berhenti, pada runtime yang sama.
# Setelah patch ini, jalankan kembali cell S1 dan S2 untuk melatih head yang benar.
# Cache BGE tetap dapat digunakan; bobot model head lama tidak dilanjutkan.

class SingleEncoderJoint(nn.Module):
    def __init__(self, scenario, roberta, cfg):
        super().__init__()
        self.scenario, self.roberta = scenario, roberta
        width = 768 if scenario == "S1" else 1024
        self.norm = nn.LayerNorm(width)
        self.trait_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(width, cfg["simple_hidden"]),
                    nn.GELU(),
                    nn.Dropout(cfg["simple_dropout"]),
                    nn.Linear(cfg["simple_hidden"], 1),
                )
                for name, *_ in TRAITS
            }
        )
        # Subtotal tetap tugas tambahan, terpisah dari empat MLP trait.
        self.total_head = nn.Sequential(
            nn.Linear(width, cfg["simple_hidden"]),
            nn.GELU(),
            nn.Dropout(cfg["simple_dropout"]),
            nn.Linear(cfg["simple_hidden"], 1),
        )

    def forward(self, windows=None, mapping=None, n_essays=None, bge=None, **unused):
        if self.scenario == "S1":
            hidden = self.roberta(**windows, return_dict=True).last_hidden_state
            features = mean_by_essay(hidden[:, 0], mapping, n_essays)
        else:
            features = bge
        features = self.norm(features)
        traits = torch.cat([self.trait_heads[name](features) for name, *_ in TRAITS], dim=1)
        return torch.cat([traits, self.total_head(features)], dim=1).sigmoid()

def configure_scenario(shared, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Skenario harus S1, S2, atau S3.")
    cfg = {**shared, "scenario": scenario}
    cfg.update(
        candidate=scenario + "_combined_rubric_input",
        encoder_lr=5e-6,
        s3_encoder_lr=5e-6,
        head_lr=1e-4,
        projection_lr=1e-4,
        s3_mlp_lr=1e-4,
        s3_layers_lr=1e-4,
        total_head_lr=1e-4,
        weight_decay=0.03,
        warmup_ratio=0.10,
        total_loss_weight=0.25,
        organization_loss_ratio=1.0,
        input_policy="joint_four_fields_sliding_v1",
        input_format="single_sequence",
        rubric_encoder={
            "S1": "RoBERTa joint input",
            "S2": "BGE-M3 joint input",
            "S3": "RoBERTa + BGE-M3 joint input",
        }[scenario],
        parent_recipe="standard_lr_combined_rubric_input",
        training_parameter_source="fixed_encoder_5e-6_head_1e-4",
    )
    if scenario in ("S1", "S2"):
        cfg.update(simple_dropout=0.30, simple_hidden=256,
                   single_encoder_architecture="four_independent_trait_mlps_v1")
    else:
        cfg.update(s3_mlp_dropout=0.30)
    return cfg

def scenario_settings_table(shared):
    return pd.DataFrame(
        [
            {
                "Skenario": "S1",
                "Arsitektur": "RoBERTa → rata-rata CLS → empat MLP trait 768–256–1; subtotal terpisah",
                "Encoder dilatih": "RoBERTa",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
            {
                "Skenario": "S2",
                "Arsitektur": "BGE frozen → rata-rata CLS + L2 → empat MLP trait 1024–256–1; subtotal terpisah",
                "Encoder dilatih": "Tidak ada; MLP dilatih",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
            {
                "Skenario": "S3",
                "Arsitektur": "RoBERTa + ScalarMix per trait; BGE frozen → proyeksi → concat → head per trait",
                "Encoder dilatih": "RoBERTa",
                "Input": "Soal, kunci, empat rubrik, jawaban",
            },
        ]
    )

print("Perbaikan terpasang: empat MLP trait terpisah pada S1 dan S2.")
print("Head subtotal tetap cabang tambahan; pemilihan epoch hanya empat trait.")
print("Jalankan kembali cell skenario yang ingin dilatih. Cache fitur BGE tetap dipakai.")
