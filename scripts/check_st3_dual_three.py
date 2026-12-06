"""Technical Run-all checks: synthetic models, never research GPU results."""

import ast
import builtins
import hashlib
import json
import os
import subprocess
import symtable
import sys
import tempfile
import types
import zipfile
from unittest.mock import patch
from pathlib import Path

os.environ.update(USE_TF="0", USE_FLAX="0", USE_TORCH="1", HF_HOME="/tmp/st3-dual-qa-hf")
import nbformat
import numpy as np
import torch
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

SIGMOID = "--sigmoid" in sys.argv
m = importlib.import_module("st3_dual_three_sigmoid" if SIGMOID else "st3_dual_three")
import single_rubric_st2 as old
from check_st1_single_rubric import Tok

ROOT = Path(__file__).resolve().parents[1]


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=4, hidden_size=768)
        self.embedding = torch.nn.Embedding(256, 768)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(768, 768, bias=False) for _ in range(4)])

    def forward(
        self, input_ids, attention_mask=None, output_hidden_states=False, return_dict=True, **kw
    ):
        x = self.embedding(input_ids)
        # Contextual CLS makes the rubric depend on its content in this small fixture.
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        context = (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        x = x + context
        states = [x]
        for layer in self.layers:
            x = torch.tanh(layer(x))
            states.append(x)
        return types.SimpleNamespace(last_hidden_state=x, hidden_states=tuple(states))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(4444)
    name = "AES_ST3_Dual_Rubrik_S1S2S3" + ("_Sigmoid" if SIGMOID else "") + ".ipynb"
    path = ROOT / "skripsi_final/notebook" / name
    notebook = json.loads(path.read_text())
    nbformat.validate(nbformat.from_dict(notebook))
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(codes) == 16
    assert all(
        i and notebook["cells"][i - 1]["cell_type"] == "markdown"
        for i, c in enumerate(notebook["cells"])
        if c["cell_type"] == "code"
    )
    fingerprint = notebook["metadata"]["aes"]["code_sha256"]
    canonical = "\n\n".join(s.replace(fingerprint, "__CODE_SHA256__").rstrip() for s in codes)
    assert hashlib.sha256(canonical.encode()).hexdigest() == fingerprint == m.CODE_SHA256
    setup = next(s for s in codes if "# Setup text-only" in s)
    # Reproduce Colab's preloaded ipywidgets7. Setup must neither reject nor upgrade it.
    import importlib.metadata as metadata

    actual_version = metadata.version
    seen = []

    def fake_version(name):
        seen.append(name)
        return "7.7.1" if name == "ipywidgets" else actual_version(name)

    widget = types.ModuleType("ipywidgets")
    widget.__version__ = "7.7.1"
    with (
        patch.dict(sys.modules, {"ipywidgets": widget}),
        patch.object(metadata, "version", side_effect=fake_version),
        patch.object(
            subprocess, "check_call", side_effect=AssertionError("Unexpected pip install")
        ),
    ):
        exec(compile(setup, "actual setup cell", "exec"), {})
    assert "ipywidgets" not in seen
    print("PASS actual setup cell with preloaded ipywidgets7; no rejection, pip upgrade or restart")
    for cell in codes:
        compile(cell, "ST3 native", "exec")
    tree = symtable.symtable("\n\n".join(codes), "ST3", "exec")
    defined = set(tree.get_identifiers()) | set(dir(builtins))
    missing = set()

    def check_globals(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in defined:
                missing.add(symbol.get_name())
        for child in table.get_children():
            check_globals(child)

    check_globals(tree)
    assert not missing, missing
    assert all(
        not c.get("outputs") and c.get("execution_count") is None
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    )
    assert not any(
        s in "\n".join(codes)
        for s in ["files.upload(", "drive.mount(", "import_protobuf", "MAE", "recall", "tolerance"]
    )
    print("PASS native schema, fingerprint, globals, no manual inputs/extra metrics")
    tok = Tok()
    cfg = {**m.CFG, "epochs": 2, "effective_batch": 4, "patience": 1, "show_progress": False}
    windows, _ = m.content_windows("rubric descriptor", tok)
    padded = tok.pad(windows, return_tensors="pt")
    cfg.update(
        rubric_roberta_ids=padded["input_ids"].tolist(),
        rubric_roberta_mask=padded["attention_mask"].tolist(),
    )
    bge_rubric = torch.nn.functional.normalize(torch.randn(1, 1024), dim=1)
    rb_rubric = torch.nn.functional.normalize(torch.randn(1, 768), dim=1)
    torch.manual_seed(123)
    base = old.SingleScoreModel(TinyEncoder(), bge_rubric, {**cfg, "scenario": "S3"}).eval()
    torch.manual_seed(123)
    model = m.SingleScoreModel(TinyEncoder(), bge_rubric, {**cfg, "scenario": "S3"}).eval()
    assert (
        sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
        == 98304
    )
    assert model.rubric_query.weight.shape == (128, 1792)
    assert torch.equal(model.rubric_query.weight[:, :1024], base.rubric_query.weight)
    assert torch.count_nonzero(model.rubric_query.weight[:, 1024:]) == 0
    groups = m.optimizer_groups(model, cfg)
    actual_ids = [id(p) for group in groups for p in group["params"]]
    assert (
        len(actual_ids)
        == len(set(actual_ids))
        == len([p for p in model.parameters() if p.requires_grad])
    )
    rows = [
        {
            "row_id": f"fixture_{i:02d}",
            "student": f"s{i}",
            "school": "synthetic",
            "response_number": str(i % 2 + 1),
            "source_row": i + 2,
            "question": "q",
            "reference": "key",
            "text": f"answer {i}",
            "raw_text": f"answer {i}",
        }
        for i in range(12)
    ]
    bundle = m.Bundle(
        rows,
        np.array([4, 5, 6, 7, 8, 9, 10, 4, 5, 6, 7, 8], np.float32),
        np.arange(12),
        "fixture",
        {
            "before": 13,
            "retained": 12,
            "students": 12,
            "excluded": [
                {
                    "row_id": "excluded",
                    "source_row": 14,
                    "question_no": "1",
                    "question": "q",
                    "reference": "k",
                    "answer": "0",
                    "teacher_subtotal": 0.0,
                    "reason": "fixture_pending",
                }
            ],
        },
    )
    bge = torch.nn.functional.normalize(torch.randn(12, 1024), dim=1)
    with torch.no_grad():
        a = old.Engine(base, bundle, bge, {**cfg, "scenario": "S3"}, tok).forward([0])
        b = m.Engine(model, bundle, bge, {**cfg, "scenario": "S3"}, tok).forward([0])
    for key, value in base.state_dict().items():
        if key != "rubric_query.weight":
            assert torch.equal(value, model.state_dict()[key]), key
    # Different GEMM widths/storage can change CPU rounding at the last bits.
    torch.testing.assert_close(a.sigmoid() if SIGMOID else a, b, atol=1e-5, rtol=1e-4)
    # Activate the zero-start path for an isolated gradient/content-sensitivity check.
    with torch.no_grad():
        model.rubric_query.weight[:, 1024:].normal_(std=0.02)
        model.rubric_residual.weight.normal_(std=0.01)
    model.train()
    retained = []

    def record(module, args, output):
        output.last_hidden_state.retain_grad()
        retained.append(output.last_hidden_state)

    handle = model.roberta.register_forward_hook(record)
    value = m.Engine(model, bundle, bge, {**cfg, "scenario": "S3"}, tok).forward([0])
    value.square().sum().backward()
    assert len(retained) == 2 and all(
        t.grad is not None and t.grad.abs().sum() > 0 for t in retained
    )
    assert model.rubric_query.weight.grad[:, :1024].abs().sum() > 0
    assert model.rubric_query.weight.grad[:, 1024:].abs().sum() > 0
    handle.remove()
    # No BGE input can influence S1, and S2 contains no RoBERTa.
    s1 = m.SingleScoreModel(TinyEncoder(), rb_rubric, {**cfg, "scenario": "S1"}).eval()
    with torch.no_grad():
        assert torch.equal(
            m.Engine(s1, bundle, bge, cfg, tok).forward([0]),
            m.Engine(s1, bundle, bge * 200, cfg, tok).forward([0]),
        )
    s2 = m.SingleScoreModel(None, bge_rubric, {**cfg, "scenario": "S2"})
    assert not hasattr(s2, "roberta")
    if SIGMOID:
        for scenario, instance in [("S1", s1), ("S2", s2), ("S3", model)]:
            engine = m.Engine(instance, bundle, bge, {**cfg, "scenario": scenario}, tok)
            with torch.no_grad():
                prediction = engine.forward([0])
                assert bool(((prediction >= 0) & (prediction <= 1)).all())
                raw = engine.predict([0])
                assert bool(((raw >= 0) & (raw <= 10)).all())
                old_bias = instance.head[-1].bias.clone()
                for bias in [-50.0, 50.0]:
                    instance.head[-1].bias.fill_(bias)
                    extreme = engine.forward([0])
                    assert bool(((extreme >= 0) & (extreme <= 1)).all())
                instance.head[-1].bias.copy_(old_bias)
        print(
            "PASS sigmoid train/inference bounds on all three scenarios, including extreme logits"
        )
    del model, base, s1, s2
    print(
        "PASS independent encoder branches, concat1792, +98304 parameters, initial parity and live rubric gradients"
    )
    check = m.displayed_metrics(m.score_metrics([4, 6, 10], [5, 5, 10], cfg))
    assert abs(check["RMSE"] - np.sqrt(2 / 3) / 10) < 1e-12
    assert set(check) == {"RMSE", "Pearson", "QWK", "Gwet AC2"}
    assert m.score_metrics([5, 5], [5, 5], cfg)["Pearson"] is None
    assert m.score_metrics([4, 10], [10, 4], cfg)["QWK"] == -1
    with tempfile.TemporaryDirectory(prefix="st3-dual-qa-") as directory:
        root = Path(directory)
        paths = m.download_inputs(root)
        downloads_seen = []
        fake_colab = types.ModuleType("google.colab")
        fake_colab.files = types.SimpleNamespace(download=lambda path: downloads_seen.append(path))
        sample = root / "S1_Report_001.zip"
        sample.write_bytes(b"fixture")
        with patch.dict(sys.modules, {"google.colab": fake_colab, "ipywidgets": None}):
            m.download_final_result([sample])
        assert downloads_seen == [str(sample)]
        # A broken optional widget must not block saving the report either.
        broken = types.ModuleType("ipywidgets")
        broken.Dropdown = lambda **kw: (_ for _ in ()).throw(RuntimeError("fixture widget failure"))
        with patch.dict(sys.modules, {"google.colab": fake_colab, "ipywidgets": broken}):
            m.download_final_result([sample])
        assert downloads_seen == [str(sample), str(sample)]
        print("PASS report download fallback with absent/broken widgets; one automatic report only")
        actual = m.read_data(paths["dataset"])
        actual_split = m.make_split(actual, m.CFG)
        records, rubric_text = m.read_rubric(paths["rubric"])
        assert (actual.summary["before"], len(actual.rows), len(actual.summary["excluded"])) == (
            2690,
            2688,
            2,
        )
        assert (
            actual_split["split_sha256"]
            == "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc"
        )
        assert len(records) == 14
        print("PASS real automatic GitHub inputs, source zeros preserved, rubric and exact split")
        # Execute EVERY native cell in order. Replace only external/pretrained/input size for QA.
        namespace = {"__name__": "st3_fixture"}
        data_done = False
        real_download = m.download_inputs
        calls = {"test": 0}

        def before_statement(statement):
            nonlocal data_done
            if statement.startswith("ROOT ="):
                namespace["download_inputs"] = lambda folder: paths
                data_done = True
            if statement.startswith("tokens ="):
                assert data_done
                namespace.update(bundle=bundle, split=m.make_split(bundle, cfg))
                namespace["CFG"].update(
                    {
                        k: v
                        for k, v in cfg.items()
                        if k not in ["rubric_roberta_ids", "rubric_roberta_mask"]
                    }
                )
                namespace["tokenizer"] = lambda cfg, role: tok
                namespace["rubric_text"] = "rubric descriptor"
                namespace["ROOT"] = root / "native_run"
                namespace["ROOT"].mkdir()
            if " = prepare_features(bundle," in statement:
                namespace["encoder"] = lambda cfg, role: TinyEncoder()
                namespace["prepare_features"] = lambda *args: (bge, bge_rubric, [])
                namespace["prepare_roberta_rubric"] = lambda *args: rb_rubric
            if statement.startswith("comparison ="):
                namespace["download_final_result"] = lambda paths: None

        namespace["__qa_before"] = before_statement
        for number, cell in enumerate(codes):
            if "# Setup text-only" in cell:
                continue  # Already exercised above with preloaded widget7.
            tree = ast.parse(cell)
            body = []
            for node in tree.body:
                hook = ast.Expr(
                    value=ast.Call(
                        func=ast.Name(id="__qa_before", ctx=ast.Load()),
                        args=[ast.Constant(ast.unparse(node))],
                        keywords=[],
                    )
                )
                body.extend([hook, node])
            tree.body = body
            ast.fix_missing_locations(tree)
            exec(compile(tree, f"native process cell{number}", "exec"), namespace)
        reports = namespace["reports"]
        folders = namespace["run_dirs"]
        assert set(reports) == {"S1", "S2", "S3"}
        for scenario, report in reports.items():
            assert len(report["folds"]) == 5
            assert report["refit"]["training"]["schedule_horizon_epochs"] == cfg["epochs"]
            assert not report["selection"]["test_used_for_selection"]
            assert len(report["test"]["predictions"]) == len(namespace["split"]["test"])
            # Completed run cannot call fit/TEST again.
            namespace["fit"] = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("Unexpected retraining")
            )
            cached = namespace["run_training"](
                bundle,
                bge,
                rb_rubric if scenario == "S1" else bge_rubric,
                report["cfg"],
                tok,
                namespace["split"],
                folders[scenario],
            )
            assert cached == report
            book = load_workbook(
                folders[scenario] / "04_Prediksi_dan_Evaluasi.xlsx", read_only=True, data_only=True
            )
            assert book["Empat Metrik"].max_column == 5
            assert book["Semua Jawaban"].max_row == 14
            book.close()
            with np.load(folders[scenario] / "rubric_final_vectors.npz") as vectors:
                assert ("concatenated" in vectors.files) == (scenario == "S3")
                if scenario == "S3":
                    assert vectors["concatenated"].shape == (1, 1792)
        downloads = namespace["download_paths"]
        assert len({p.name for p in downloads}) == len(downloads)
        for path in downloads:
            assert path.stat().st_size <= 30000000
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
        book = load_workbook(namespace["ROOT"] / "Perbandingan_S1_S2_S3.xlsx", read_only=True)
        assert book["Empat Metrik"].max_row == 10
        book.close()
        # Verify one complete weights reconstruction against every original tensor.
        selected = [p for p in downloads if p.name.startswith("S3_Weights_")]
        target = root / "reconstruct"
        target.mkdir()
        for p in selected:
            if p.name.endswith("_Index.zip"):
                with zipfile.ZipFile(p) as z:
                    z.extractall(target)
            else:
                import shutil

                shutil.copy2(p, target / p.name)
        subprocess.run([sys.executable, str(target / "reconstruct_final.py")], check=True)
        expected = torch.load(folders["S3"] / "model_final_refit.pt", weights_only=True)[
            "state_dict"
        ]
        recovered = torch.load(target / "model_final_refit.pt", weights_only=True)["state_dict"]
        assert set(expected) == set(recovered)
        assert all(torch.equal(v, recovered[k]) for k, v in expected.items())
        print(
            "PASS ALL native code cells; 15 CV + 3 refits + 3 TEST, cache/no retraining, Excel and 9-row comparison"
        )
        print(
            "PASS standalone ZIP CRC/size/unique names and complete standard tensor reconstruction"
        )


if __name__ == "__main__":
    main()
