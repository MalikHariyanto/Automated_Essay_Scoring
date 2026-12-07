"""Check actual optimizer rates, then exercise all native cells with synthetic encoders."""

import ast
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.update(USE_TF="0", USE_FLAX="0", HF_HOME="/tmp/aes-standard-lr-hf")
import torch
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import final_dual_standard_lr as model_code
import final_dual_hp_transfer as parent


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=4, hidden_size=768)
        self.embedding = torch.nn.Embedding(256, 768)
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(768, 768, bias=False) for _ in range(4)
        ])

    def forward(self, input_ids, attention_mask=None, **kwargs):
        value = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).to(value.dtype)
        value = value + (value * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        states = [value]
        for layer in self.layers:
            value = torch.tanh(layer(value))
            states.append(value)
        return types.SimpleNamespace(last_hidden_state=value, hidden_states=tuple(states))


def definitions(path):
    return {node.name: ast.dump(node) for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def main():
    torch.set_num_threads(2)
    before = definitions(ROOT / "scripts/final_dual_hp_transfer.py")
    after = definitions(ROOT / "scripts/final_dual_standard_lr.py")
    changed = {key for key in before if before[key] != after[key]}
    assert changed == {"configure_scenario", "joint_optimizer_groups", "export_report"}, changed
    # export_report differs only in the distinct backup filename.
    new_export = (ROOT / "scripts/final_dual_standard_lr.py").read_text().replace(
        "AES_Final_Dual_Standard_LR_Backup.zip", "AES_Final_Dual_HP_Transfer_Backup.zip")
    tree = ast.parse(new_export)
    assert ast.dump(next(n for n in tree.body if getattr(n, "name", "") == "export_report")) == before["export_report"]

    with tempfile.TemporaryDirectory(prefix="standard-lr-vocab-") as directory:
        vocab = Path(directory) / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquestion\nanswer\nshort\nreference\nrubric\nsoal\njawaban\nreferensi\n:\n" + "\n".join([*(f"word{i}" for i in range(100)), *(f"##{i}" for i in range(10))]))

        class RubricTok(BertTokenizerFast):
            def __init__(self):
                super().__init__(vocab_file=str(vocab))

        model_code.tokenizer = lambda *a, **k: RubricTok()
        model_code.encoder = lambda *a, **k: TinyEncoder()
        rubric = torch.randn(4, 1024)
        shared = {**model_code.BASE_CONFIG,
                  "rubric_texts": {name: "rubric " + name for name, *_ in model_code.TRAITS}}
        for scenario in ["S1", "S2", "S3"]:
            cfg = model_code.configure_scenario(shared, scenario)
            old = parent.configure_scenario(shared, scenario)
            for key in ["weight_decay", "warmup_ratio", "total_loss_weight", "organization_loss_ratio",
                        "s3_mlp_dropout", "simple_dropout", "seed", "epochs", "effective_batch"]:
                assert cfg.get(key) == old.get(key), (scenario, key)
            model = model_code.make_joint_model(cfg, rubric)
            groups = model_code.joint_optimizer_groups(model, cfg)
            rates = {group["name"]: group["lr"] for group in groups}
            if scenario == "S3":
                assert rates == {"roberta": 5e-6, "projection": 1e-4, "head": 1e-4,
                                 "pooling_norm": 1e-4, "rubric": 3e-5, "total_head": 1e-4}, rates
            else:
                expected = {"rubric": 3e-5, "head": 1e-4}
                if scenario == "S1":
                    expected["roberta"] = 5e-6
                assert rates == expected, rates
            members = [id(p) for group in groups for p in group["params"]]
            assert len(members) == len(set(members)) == len([p for p in model.parameters() if p.requires_grad])
            print("PASS actual optimizer coverage/rates", scenario, rates, flush=True)
            del model

        # Supply the fixture classes required by the existing end-to-end checker.
        fixture_encoder = types.ModuleType("check_st3_refit")
        fixture_encoder.TinyEncoder = TinyEncoder
        fixture_tokenizer = types.ModuleType("check_e48_dual_rubric")
        fixture_tokenizer.RubricTok = RubricTok
        sys.modules[fixture_encoder.__name__] = fixture_encoder
        sys.modules[fixture_tokenizer.__name__] = fixture_tokenizer
        qa = (ROOT / "scripts/check_final_rubric_scenarios.py").read_text()
        qa = qa.replace("import final_rubric_scenarios as m", "import final_dual_standard_lr as m")
        qa = qa.replace("AES_Final_Dual_Rubrik_S1S2S3.ipynb", "AES_Final_Dual_Rubrik_S1S2S3_Standard_LR.ipynb")
        qa = qa.replace('"scripts/final_rubric_scenarios.py"', '"scripts/final_dual_standard_lr.py"')
        namespace = {"__name__": "standard_lr_native_qa", "__file__": __file__}
        exec(compile(qa, "standard_lr_native_qa", "exec"), namespace)
        namespace["main"]()


if __name__ == "__main__":
    main()
