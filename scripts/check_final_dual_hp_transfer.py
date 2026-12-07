"""Check transferred rates, unchanged architecture and all14 Colab process cells."""

import ast
import os
from pathlib import Path
from unittest.mock import patch

os.environ.update(USE_TF="0", USE_FLAX="0", USE_TORCH="1", HF_HOME="/tmp/dual-hp-qa-hf")
import torch
import final_dual_hp_transfer as m
import final_rubric_scenarios as parent
from check_e48_dual_rubric import RubricTok
from check_st3_refit import TinyEncoder

ROOT = Path(__file__).resolve().parents[1]


def definitions(path):
    # The backup filename differs to keep experiment downloads distinct.
    source = path.read_text().replace(
        "AES_Final_Dual_HP_Transfer_Backup.zip", "AES_Final_Rubrik_Backup.zip"
    )
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


def main():
    before = definitions(ROOT / "scripts/final_rubric_scenarios.py")
    after = definitions(ROOT / "scripts/final_dual_hp_transfer.py")
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {"configure_scenario", "scenario_settings_table"}, changed
    # S1/S2 retain exactly the same settings; S3 alone receives the transferred package.
    for scenario in ["S1", "S2"]:
        assert m.configure_scenario(m.BASE_CONFIG, scenario) == parent.configure_scenario(
            parent.BASE_CONFIG, scenario
        )
    cfg = m.configure_scenario(m.BASE_CONFIG, "S3")
    old = parent.configure_scenario(parent.BASE_CONFIG, "S3")
    expected = {
        "encoder_lr": 1.640743321580258e-5,
        "s3_encoder_lr": 1.640743321580258e-5,
        "head_lr": 3.345252006826264e-5,
        "projection_lr": 3.345252006826264e-5,
        "s3_mlp_lr": 3.345252006826264e-5,
        "s3_layers_lr": 3.345252006826264e-5,
        "rubric_lr": 3.345252006826264e-5,
        "total_head_lr": 3.345252006826264e-5,
        "weight_decay": 0.03,
        "s3_mlp_dropout": 0.3,
        "total_loss_weight": 0.25,
        "organization_loss_ratio": 1.0,
    }
    for key, value in expected.items():
        assert cfg[key] == value, (key, cfg[key], value)
    changed_keys = {k for k in old.keys() | cfg.keys() if old.get(k) != cfg.get(k)}
    assert changed_keys == set(expected) | {
        "candidate",
        "parent_recipe",
        "training_parameter_source",
    }, changed_keys
    for key in [
        "seed",
        "epochs",
        "early_stopping_patience",
        "effective_batch",
        "micro_batch",
        "warmup_ratio",
        "scalar_mix_layers",
        "scalar_mix_gamma_initial",
        "s3_fusion",
        "fusion_layer_norm",
        "rubric_heads",
        "rubric_query_dim",
        "rubric_dropout",
        "trait_hidden",
        "ema_maximum_decay",
        "ema_offset",
        "output_parameterization",
    ]:
        assert cfg[key] == old[key], key
    cfg["rubric_texts"] = {name: "rubric " + name for name, *_ in m.TRAITS}
    rubric = torch.randn(4, 1024)
    with patch.object(m, "tokenizer", return_value=RubricTok()):
        model = m.FusionJoint(TinyEncoder(), cfg, rubric)
    groups = m.e48_optimizer_groups(model, cfg)
    rates = {g["name"]: g["lr"] for g in groups}
    assert rates == {
        "roberta": expected["s3_encoder_lr"],
        "projection": expected["projection_lr"],
        "head": expected["s3_mlp_lr"],
        "pooling_norm": expected["s3_layers_lr"],
        "rubric": expected["rubric_lr"],
        "total_head": expected["total_head_lr"],
    }, rates
    scalar_ids = {id(p) for p in model.scalar_mix.parameters()}
    actual_ids = {id(p) for g in groups if g["name"] == "pooling_norm" for p in g["params"]}
    assert scalar_ids and scalar_ids <= actual_ids
    assert all(head[2].p == 0.3 for head in model.head.heads.values())
    assert model.total_head[2].p == 0.3 and model.head.rubric_dropout.p == 0.1
    assert model.scalar_mix["isi"].logits.numel() == 4
    del model
    print(
        "PASS only S3 training settings changed; all6 optimizer groups/rates and retained ScalarMix/architecture verified"
    )

    # Reuse the established full notebook QA against the new runtime/notebook.
    # External encoder calls are substituted with synthetic fixtures, never research GPU results.
    qa = (ROOT / "scripts/check_final_rubric_scenarios.py").read_text()
    qa = qa.replace("import final_rubric_scenarios as m", "import final_dual_hp_transfer as m")
    qa = qa.replace(
        "AES_Final_Dual_Rubrik_S1S2S3.ipynb",
        "AES_Final_Dual_Rubrik_S1S2S3_HP_Transfer.ipynb",
    )
    qa = qa.replace('"scripts/final_rubric_scenarios.py"', '"scripts/final_dual_hp_transfer.py"')
    namespace = {"__name__": "transfer_notebook_qa", "__file__": __file__}
    exec(compile(qa, "transfer_notebook_qa", "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
