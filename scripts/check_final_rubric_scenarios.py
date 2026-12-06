"""Run every process cell with synthetic encoders; verify each scenario's own rubric path."""

import ast
import builtins
import hashlib
import json
import os
import subprocess
import sys
import symtable
import tempfile
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.update(USE_TF="0", USE_FLAX="0", USE_TORCH="1", HF_HOME="/tmp/final-rubric-qa-hf")
import numpy as np
import torch
import nbformat
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_rubric_scenarios as m
import dual_three as parent
from check_st3_refit import TinyEncoder
from check_e48_dual_rubric import RubricTok

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    torch.manual_seed(312)
    path = ROOT / "skripsi_final/notebook/AES_Final_Dual_Rubrik_S1S2S3.ipynb"
    notebook = json.loads(path.read_text())
    nbformat.validate(nbformat.from_dict(notebook))
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(codes) == 14
    fingerprint = notebook["metadata"]["aes_final"]["code_sha256"]
    assert (
        hashlib.sha256(
            "\n\n".join(c.replace(fingerprint, "__CODE_SHA256__").rstrip() for c in codes).encode()
        ).hexdigest()
        == fingerprint
        == m.CODE_SHA256
    )
    assert all(
        not c.get("outputs") and c.get("execution_count") is None
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    )
    assert all(
        i and notebook["cells"][i - 1]["cell_type"] == "markdown"
        for i, c in enumerate(notebook["cells"])
        if c["cell_type"] == "code"
    )
    source = "\n\n".join(codes)
    assert not any(
        x in source
        for x in [
            "files.upload(",
            "drive.mount(",
            "import_protobuf",
            "optuna.create_study",
            "ipywidgets>=8",
        ]
    )
    for code in codes:
        compile(code, "native process", "exec")
    symbols = symtable.symtable(source, "native", "exec")
    defined = set(symbols.get_identifiers()) | set(dir(builtins))
    missing = set()

    def scan(table):
        for symbol in table.get_symbols():
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in defined:
                missing.add(symbol.get_name())
        for child in table.get_children():
            scan(child)

    scan(symbols)
    assert not missing, missing

    # Common S3 and training operations must remain the prior, checked recipe.
    def defs(text):
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in ast.parse(text).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }

    before = defs((ROOT / "scripts/dual_three.py").read_text())
    after = defs((ROOT / "scripts/final_rubric_scenarios.py").read_text())
    for name in [
        "MultiTraitModel",
        "FusionJoint",
        "PromptAwareHeads",
        "train_joint",
        "joint_loss",
        "selection_score",
        "e48_optimizer_groups",
        "four_metrics",
        "write_workbook",
    ]:
        assert before[name] == after[name], name
    print(
        "PASS 14 process cells, schema, globals, fingerprint, unchanged S3/training/evaluation recipe"
    )
    with tempfile.TemporaryDirectory(prefix="rubric-scenarios-") as directory:
        temp = Path(directory)
        paths = m.download_inputs(temp / "inputs")
        actual = m.validate_dataset(paths["dataset"])
        assert actual.summary["before_cleaning"] == 2690 and len(actual.rows) == 2688
        assert len(actual.summary["excluded_records"]) == 2
        assert (
            m.make_joint_split(actual)["split_sha256"]
            == "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc"
        )
        texts = m.rubric_excel_descriptors(paths["rubric"].read_bytes())
        assert set(texts) == {n for n, *_ in m.TRAITS}
        print(
            "PASS real GitHub input checksums, source2690 including zeros, active2688 and exact split"
        )
        cfg = {
            **m.BASE_CONFIG,
            "epochs": 2,
            "effective_batch": 4,
            "early_stopping_patience": 1,
            "device": "cpu",
            "output": str(temp / "cache"),
            "rubric_texts": {n: "rubric " + n for n, *_ in m.TRAITS},
            "rubric_descriptors_sha256": "fixture",
        }
        rows = [
            {
                "row_id": f"fixture{i}",
                "student": f"s{i}",
                "school": "synthetic",
                "response_number": str(i % 10 + 1),
                "question": "short question",
                "reference": "short reference",
                "text": f"answer{i}",
                "raw_text": f"answer{i}",
            }
            for i in range(12)
        ]
        labels = np.array(
            [[1 + i % 4, 1 + i % 2, 1 + (i // 2) % 2, 1 + (i // 3) % 2] for i in range(12)],
            np.float32,
        )
        bundle = m.Bundle(
            rows,
            labels,
            np.arange(12),
            "SYNTHETIC",
            {
                "before_cleaning": 14,
                "after_cleaning": 12,
                "students_retained": 12,
                "excluded_records": [
                    {
                        "ID_Jawaban": "pending1",
                        "ID_Siswa": "s0",
                        "No_Soal": 10,
                        "Alasan": "fixture",
                        "Jawaban": "pending text1",
                    },
                    {
                        "ID_Jawaban": "pending2",
                        "ID_Siswa": "s1",
                        "No_Soal": 10,
                        "Alasan": "fixture",
                        "Jawaban": "pending text2",
                    },
                ],
            },
        )
        split = m.make_joint_split(bundle)
        bge = torch.nn.functional.normalize(torch.randn(12, 1024), dim=1)
        rubric = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)
        tok = RubricTok()
        m.tokenizer = lambda *a, **k: tok
        m.encoder = lambda *a, **k: TinyEncoder()
        for scenario in ["S1", "S2"]:
            sc = m.configure_scenario(cfg, scenario)
            torch.manual_seed(44)
            baseline = parent.SingleEncoderJoint(
                scenario, TinyEncoder() if scenario == "S1" else None, sc
            ).eval()
            torch.manual_seed(44)
            model = m.make_joint_model(sc, None if scenario == "S1" else rubric).eval()
            extra = sum(p.numel() for p in model.parameters()) - sum(
                p.numel() for p in baseline.parameters()
            )
            assert extra == sc["new_parameters"] == (248832 if scenario == "S1" else 278784)
            for key, value in baseline.state_dict().items():
                assert torch.equal(value, model.state_dict()[key])
            assert all(torch.count_nonzero(layer.weight) == 0 for layer in model.rubric_readouts)
            groups = m.joint_optimizer_groups(model, sc)
            members = [id(p) for group in groups for p in group["params"]]
            assert (
                len(members)
                == len(set(members))
                == len([p for p in model.parameters() if p.requires_grad])
            )
            with torch.no_grad():
                old_value = parent.JointEngine(baseline, bundle, bge, sc, tok).predict([0])
                new_value = m.JointEngine(
                    model, bundle, None if scenario == "S1" else bge, sc, tok
                ).predict([0])
            np.testing.assert_allclose(old_value, new_value, rtol=1e-5, atol=1e-6)
            with torch.no_grad():
                for layer in model.rubric_readouts:
                    layer.weight.normal_(0, 0.01)
            if scenario == "S1":
                assert not any("bge" in n for n in model.state_dict())

                class Forbidden:
                    def __getitem__(self, key):
                        raise AssertionError("S1 read BGE data")

                engine = m.JointEngine(model, bundle, Forbidden(), sc, tok)
                with torch.no_grad():
                    first = engine.predict([0])
                model.train()
                captured = []

                def hook(module, args, out):
                    out.last_hidden_state.retain_grad()
                    captured.append(out.last_hidden_state)

                handle = model.roberta.register_forward_hook(hook)
                engine.forward([0]).sum().backward()
                assert len(captured) == 2 and all(
                    x.grad is not None and x.grad.abs().sum() > 0 for x in captured
                )
                assert all(
                    layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
                    for layer in model.rubric_queries
                )
                handle.remove()
                model.eval()
                with torch.no_grad():
                    saved = model.roberta_rubric_ids.clone()
                    model.roberta_rubric_ids[:, 1] = 7
                    changed = engine.predict([0])
                    model.roberta_rubric_ids.copy_(saved)
                assert not np.allclose(first, changed, atol=1e-8, rtol=0)
            else:
                assert model.roberta is None and not any(
                    n.startswith("roberta.") for n in model.state_dict()
                )
                assert not model.bge_rubric_vectors.requires_grad

                class NoTokenizer:
                    def __getattr__(self, key):
                        raise AssertionError("S2 called tokenizer")

                engine = m.JointEngine(model, bundle, bge, sc, NoTokenizer())
                engine.forward([0]).sum().backward()
                assert all(
                    layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
                    for layer in model.rubric_queries
                )
                with torch.no_grad():
                    first = engine.predict([0])
                    saved = model.bge_rubric_vectors.clone()
                    model.bge_rubric_vectors.copy_(torch.roll(saved, 1, dims=1))
                    changed = engine.predict([0])
                    model.bge_rubric_vectors.copy_(saved)
                assert not np.allclose(first, changed, atol=1e-8, rtol=0)
            del baseline, model
        print(
            "PASS S1 only RoBERTa/online rubric gradients, S2 only frozen BGE/rubric gradients, parameter counts and initial baseline parity"
        )
        sc = m.configure_scenario(cfg, "S3")
        model = m.make_joint_model(sc, rubric).eval()
        engine = m.JointEngine(model, bundle, bge, sc, tok)
        outputs = []
        handle = model.roberta.register_forward_hook(
            lambda module, args, out: outputs.append(out.last_hidden_state.detach().clone())
        )
        with torch.no_grad():
            first = engine.predict([0])
            engine.bge = torch.roll(bge, 1, dims=1)
            second = engine.predict([0])
        handle.remove()
        assert (
            len(outputs) == 4
            and torch.equal(outputs[0], outputs[2])
            and torch.equal(outputs[1], outputs[3])
        )
        assert not np.allclose(first, second, atol=1e-8, rtol=0)
        del model
        print(
            "PASS S3 independent essay/rubric encoder outputs: changing BGE changes fusion, never RoBERTa vectors"
        )
        # Execute complete published process cells. Hooks only substitute external data/encoders for QA.
        namespace = {"__name__": "native_rubric_fixture"}
        downloads = []
        fake = types.ModuleType("google.colab")
        fake.files = types.SimpleNamespace(download=lambda p: downloads.append(p))
        import importlib.metadata as metadata

        real_version = metadata.version
        widget = types.ModuleType("ipywidgets")
        widget.__version__ = "7.7.1"

        def fake_version(name):
            return "7.7.1" if name == "ipywidgets" else real_version(name)

        def before_statement(statement):
            if statement.startswith("ROOT ="):
                namespace["BASE_CONFIG"] = cfg
            if statement.startswith("input_paths = download_inputs"):
                namespace["download_inputs"] = lambda folder: paths
                namespace["validate_dataset"] = lambda path: bundle
            if statement.startswith("roberta_tokenizer ="):
                namespace["tokenizer"] = lambda *a, **k: tok
            if statement.startswith("rubric_texts ="):
                namespace["bge_features"] = lambda *a, **k: bge
                namespace["rubric_bge_features"] = lambda *a, **k: rubric
            if statement.startswith("cfg.update(") and "runtime_versions" in statement:
                namespace["encoder"] = lambda *a, **k: TinyEncoder()
            if statement.startswith("comparison ="):
                namespace["display"] = lambda x: None

        namespace["__qa_before"] = before_statement
        cwd = Path.cwd()
        native = temp / "native"
        native.mkdir()
        os.chdir(native)
        try:
            with (
                patch.dict(sys.modules, {"google.colab": fake, "ipywidgets": widget}),
                patch.object(metadata, "version", side_effect=fake_version),
                patch.object(
                    subprocess, "check_call", side_effect=AssertionError("Unexpected pip install")
                ),
            ):
                for number, cell in enumerate(codes):
                    cell = cell.replace(
                        "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc",
                        split["split_sha256"],
                    )
                    tree = ast.parse(cell)
                    body = []
                    for node in tree.body:
                        body.extend(
                            [
                                ast.Expr(
                                    value=ast.Call(
                                        func=ast.Name(id="__qa_before", ctx=ast.Load()),
                                        args=[ast.Constant(ast.unparse(node))],
                                        keywords=[],
                                    )
                                ),
                                node,
                            ]
                        )
                    tree.body = body
                    ast.fix_missing_locations(tree)
                    exec(compile(tree, f"process{number}", "exec"), namespace)
            assert set(namespace["RESULTS"]) == {"S1", "S2", "S3"} and len(downloads) == 1
            for scenario, record in namespace["RESULTS"].items():
                folder = record["folder"]
                cfg_actual = record["cfg"]
                assert len(list(folder.glob("fold_*/complete.json"))) == 5
                assert (folder / "test.json").exists() and (folder / "refit/complete.json").exists()
                if scenario in ["S1", "S2"]:
                    saved = torch.load(
                        folder / "refit/model_final_refit.pt", map_location="cpu", weights_only=True
                    )["state_dict"]
                    assert all(
                        saved[f"rubric_readouts.{i}.weight"].abs().sum() > 0 for i in range(4)
                    )
                with np.load(folder / "reports/rubric_representations_final.npz") as vectors:
                    assert ("roberta" in vectors.files) == (scenario != "S2")
                    assert ("bge" in vectors.files) == (scenario != "S1")
                    assert ("concatenated" in vectors.files) == (scenario == "S3")
                    if scenario == "S3":
                        assert vectors["concatenated"].shape == (4, 1792)
                    assert vectors["query"].shape == (4, 64)
                assert (folder / "reports/frozen_bge_for_audit.npz").exists() == (scenario != "S1")
                for filename in ["04_Prediksi_dan_Evaluasi.xlsx", "05_Riwayat_Pelatihan.xlsx"]:
                    book = load_workbook(
                        folder / "reports" / filename, read_only=True, data_only=True
                    )
                    assert "Baseline Historis" not in book.sheetnames
                    if filename.startswith("04"):
                        assert book["Pengecualian Label"].max_row == 3
                    else:
                        assert book["Parameter Skenario"].max_row == 4
                    book.close()
            # Optional S1 inference must not call BGE either.
            namespace["bge_features"] = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("S1 inference called BGE")
            )
            record = namespace["RESULTS"]["S1"]
            prediction = namespace["predict_answer"](
                "new question", "new key", "new answer", record["cfg"], rubric, record["folder"]
            )
            assert len(prediction) == 5
            book = load_workbook(
                namespace["comparison"].parent / "Perbandingan_S1_S2_S3.xlsx", read_only=True
            )
            assert book["Ringkasan"].max_row == 10
            book.close()
            for path in namespace["download_paths"]:
                assert path.stat().st_size <= 30_000_000
                with zipfile.ZipFile(path) as zipped:
                    assert zipped.testzip() is None
            assert len({p.name for p in namespace["download_paths"]}) == len(
                namespace["download_paths"]
            )
            target = temp / "reconstruct_s1"
            target.mkdir()
            import shutil

            for path in namespace["download_paths"]:
                if path.name.startswith("S1_Weights_"):
                    if path.name.endswith("_Index.zip"):
                        with zipfile.ZipFile(path) as z:
                            z.extractall(target)
                    else:
                        shutil.copy2(path, target / path.name)
            subprocess.run([sys.executable, str(target / "reconstruct_final.py")], check=True)
            original = torch.load(
                namespace["RESULTS"]["S1"]["folder"] / "refit/model_final_refit.pt",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            rebuilt = torch.load(
                target / "model_final_refit.pt", map_location="cpu", weights_only=True
            )["state_dict"]
            assert set(original) == set(rebuilt) and all(
                torch.equal(value, rebuilt[name]) for name, value in original.items()
            )
        finally:
            os.chdir(cwd)
        print(
            "PASS all14 published process cells: 15CV+3refits+3TEST, preloaded widget7 setup, separate rubric artifacts, reports/ZIP/comparison and S1 inference without BGE"
        )
    print("ALL CHECKS PASSED — synthetic models only; no research GPU result claimed")


if __name__ == "__main__":
    main()
