"""Run all three native scenarios with explicit synthetic encoders; no GPU research scores."""

import os, sys, json, hashlib, tempfile, types, ast, subprocess
from pathlib import Path

os.environ.update(USE_TF="0", USE_FLAX="0", USE_TORCH="1", HF_HOME="/tmp/three-check-hf")
import torch, numpy as np, nbformat
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_three as m
import skripsi_e48_final as old
from check_st3_refit import TinyEncoder
from check_e48_dual_rubric import RubricTok

ROOT = Path(__file__).resolve().parents[1]


def run():
    torch.set_num_threads(2)
    p = ROOT / "skripsi_final/notebook/AES_Dual_Rubrik_S1S2S3.ipynb"
    nb = json.loads(p.read_text())
    nbformat.validate(nbformat.from_dict(nb))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    fingerprint = nb["metadata"]["aes_final"]["code_sha256"]
    assert len(code) <= 20
    assert all(
        i and nb["cells"][i - 1]["cell_type"] == "markdown"
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code"
    )
    assert (
        hashlib.sha256(
            "\n\n".join(c.replace(fingerprint, "__CODE_SHA256__").rstrip() for c in code).encode()
        ).hexdigest()
        == fingerprint
        == m.CODE_SHA256
    )
    assert nb["metadata"]["aes_final"]["scenarios_trained"] == ["S1", "S2", "S3"]
    for c in code:
        compile(c, "three native", "exec")
    with tempfile.TemporaryDirectory(prefix="dual-three-") as name:
        tmp = Path(name)
        paths = m.download_inputs(tmp / "input")
        real = m.validate_dataset(paths["dataset"])
        assert len(real.rows) == 2688
        assert (
            m.make_joint_split(real)["split_sha256"]
            == "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc"
        )
        cfg = {
            **m.BASE_CONFIG,
            "epochs": 2,
            "effective_batch": 4,
            "early_stopping_patience": 1,
            "device": "cpu",
            "output": str(tmp / "cache"),
            "rubric_texts": {n: "rubric " + n for n, _, _, _ in m.TRAITS},
            "rubric_descriptors_sha256": "SYNTHETIC",
        }
        rows = [
            {
                "row_id": f"fixture{i}",
                "student": f"s{i}",
                "school": "SYNTHETIC",
                "response_number": str(i % 10 + 1),
                "question": "short question",
                "reference": "short reference",
                "text": f"answer {i}",
                "raw_text": f"answer {i}",
            }
            for i in range(12)
        ]
        y = np.array(
            [[1 + i % 4, 1 + i % 2, 1 + (i // 2) % 2, 1 + (i // 3) % 2] for i in range(12)],
            np.float32,
        )
        bundle = m.Bundle(
            rows,
            y,
            np.arange(12),
            "SYNTHETIC",
            {
                "before_cleaning": 14,
                "after_cleaning": 12,
                "students_retained": 12,
                "excluded_records": [
                    {
                        "ID_Jawaban": "pending1",
                        "Jawaban": "pending text one",
                        "ID_Siswa": "s0",
                        "No_Soal": 10,
                        "Alasan": "fixture",
                    },
                    {
                        "ID_Jawaban": "pending2",
                        "Jawaban": "pending text two",
                        "ID_Siswa": "s1",
                        "No_Soal": 10,
                        "Alasan": "fixture",
                    },
                ],
            },
        )
        split = m.make_joint_split(bundle)
        tok = RubricTok()
        m.tokenizer = lambda *a, **k: tok
        m.encoder = lambda *a, **k: TinyEncoder()
        torch.manual_seed(42)
        bge = torch.nn.functional.normalize(torch.randn(12, 1024), dim=1)
        rubric = torch.nn.functional.normalize(torch.randn(4, 1024), dim=1)
        for scenario in ["S1", "S2"]:
            c = m.configure_scenario(cfg, scenario)
            model = m.make_joint_model(c, rubric)
            assert (model.roberta is None) == (scenario == "S2") and model.head[0].in_features == (
                768 if scenario == "S1" else 1024
            )
            assert (
                model.head[0].out_features == 256
                and model.head[2].p == 0.3
                and c["total_loss_weight"] == 0.25
            )
            assert all(
                g["lr"] in [1.640743321580258e-5, 3.345252006826264e-5]
                for g in m.joint_optimizer_groups(model, c)
            )
            if scenario == "S1":
                model.eval()
                engine = m.JointEngine(model, bundle, bge, c, tok)
                a = engine.predict([0])
                engine.bge = bge * 0
                assert np.array_equal(a, engine.predict([0]))
            del model
        c = m.configure_scenario(cfg, "S3")
        torch.manual_seed(44)
        base = old.FusionJoint(TinyEncoder(), c, rubric)
        torch.manual_seed(44)
        dual = m.make_joint_model(c, rubric)
        assert (
            sum(p.numel() for p in dual.parameters()) - sum(p.numel() for p in base.parameters())
            == 196608
        )
        assert all(q.in_features == 1792 for q in dual.head.rubric_queries)
        for i, q in enumerate(dual.head.rubric_queries):
            assert (
                torch.equal(q.weight[:, :1024], base.head.rubric_queries[i].weight)
                and torch.count_nonzero(q.weight[:, 1024:]) == 0
            )
        dual.eval()
        e = m.JointEngine(dual, bundle, bge, c, tok)
        assert np.array_equal(
            e.predict([0]), old.JointEngine(base, bundle, bge, c, tok).predict([0])
        )
        # Activate only fixture rubric readouts and show gradient reaches each new concatenated block.
        with torch.no_grad():
            for q in dual.head.rubric_queries:
                q.weight[:, 1024:].normal_(0, 0.01)
            for q in dual.head.rubric_residuals:
                q.weight.normal_(0, 0.01)
        e.forward([0]).sum().backward()
        assert all(q.weight.grad[:, 1024:].norm() > 0 for q in dual.head.rubric_queries)
        del base, dual, e
        m.release()
        print(
            "PASS split/zero policy, S1 isolated RoBERTa, S2 isolated BGE, baseline hyperparameters, S3 concat1792 and gradients"
        )
        ns = {"__name__": "three_fixture"}
        downloads = []
        shown = []
        fake = types.ModuleType("google.colab")
        fake.files = types.SimpleNamespace(download=lambda p: downloads.append(p))
        saved = sys.modules.get("google.colab")
        sys.modules["google.colab"] = fake
        native = tmp / "native"
        native.mkdir()
        cwd = Path.cwd()
        os.chdir(native)
        try:

            def before_statement(statement):
                if statement.startswith("ROOT ="):
                    ns["BASE_CONFIG"] = cfg
                if statement.startswith("input_paths = download_inputs"):
                    ns["download_inputs"] = lambda folder: paths
                    ns["validate_dataset"] = lambda p: bundle
                if statement.startswith("roberta_tokenizer ="):
                    ns["tokenizer"] = lambda *a, **k: RubricTok()
                if statement.startswith("rubric_texts ="):
                    ns["bge_features"] = lambda *a, **k: bge
                    ns["rubric_bge_features"] = lambda *a, **k: rubric
                if statement.startswith("cfg.update(") and "runtime_versions" in statement:
                    ns["encoder"] = lambda *a, **k: TinyEncoder()
                if statement.startswith("comparison ="):
                    ns["display"] = lambda x: shown.append(x)

            ns["__qa_before"] = before_statement
            for i, cell in enumerate(code):
                cell = cell.replace(
                    "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc",
                    split["split_sha256"],
                )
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
                exec(compile(tree, f"Three process cell{i}", "exec"), ns)
            assert (
                set(ns["ARCHIVES"]) == {"S1", "S2", "S3"}
                and len(downloads) == 1
                and "S1_Report_" in downloads[0]
            )
            for scenario in ["S1", "S2", "S3"]:
                folder = ns["RESULTS"][scenario]["folder"]
                assert len(list(folder.glob("fold_*/complete.json"))) == 5
                assert (folder / "refit/complete.json").exists() and (folder / "test.json").exists()
                assert (folder / "reports/rubric_dual_final.npz").exists() == (scenario == "S3")
                for file in ["04_Prediksi_dan_Evaluasi.xlsx", "05_Riwayat_Pelatihan.xlsx"]:
                    book = load_workbook(folder / "reports" / file, read_only=True, data_only=True)
                    assert "Baseline Historis" not in book.sheetnames
                    book.close()
            book = load_workbook(
                ns["comparison"].parent / "Perbandingan_S1_S2_S3.xlsx",
                read_only=True,
                data_only=True,
            )
            assert book["Ringkasan"].max_row == 10
            book.close()
            assert len({p.name for p in ns["download_paths"]}) == len(ns["download_paths"])
        finally:
            os.chdir(cwd)
            if saved is None:
                sys.modules.pop("google.colab", None)
            else:
                sys.modules["google.colab"] = saved
    print(
        "ALL THREE SCENARIO CHECKS PASSED: native15CV+3refit+3TEST, reports/comparison/unique download names; synthetic encoders only"
    )


if __name__ == "__main__":
    run()
