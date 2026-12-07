"""Verify full token coverage, scenario isolation and every published native process cell."""

import ast
import builtins
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.update(USE_TF="0", USE_FLAX="0", HF_HOME="/tmp/aes-combined-input-hf")
import nbformat
import numpy as np
import torch
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, processors, normalizers
from transformers import BertTokenizerFast
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import final_combined_rubric_input as m
import final_dual_standard_lr as parent


class TinyEncoder(torch.nn.Module):
    def __init__(self, width=768):
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=4, hidden_size=width)
        self.embedding = torch.nn.Embedding(256, width)
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(width, width, bias=False) for _ in range(4)]
        )

    def forward(self, input_ids, attention_mask=None, **kwargs):
        value = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1).to(value.dtype)
        value = value + (value * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        states = [value]
        for layer in self.layers:
            value = torch.tanh(layer(value))
            states.append(value)
        return types.SimpleNamespace(last_hidden_state=value, hidden_states=tuple(states))


def fixture_tokenizer(role):
    import string

    letters = list(dict.fromkeys(string.printable + "é–→"))
    if role == "bge":
        letters = list(reversed(letters))
    vocab = {
        name: i for i, name in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *letters])
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(
        clean_text=False, handle_chinese_chars=False, strip_accents=False, lowercase=False
    )
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return BertTokenizerFast(tokenizer_object=backend, model_max_length=100000, do_lower_case=False)


def main():
    torch.set_num_threads(2)
    notebook_path = ROOT / "skripsi_final/notebook/AES_Final_Rubrik_Input_Gabungan_S1S2S3.ipynb"
    notebook = json.loads(notebook_path.read_text())
    nbformat.validate(nbformat.from_dict(notebook))
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    fingerprint = notebook["metadata"]["aes_final"]["code_sha256"]
    assert len(codes) == 14
    assert (
        hashlib.sha256(
            "\n\n".join(s.replace(fingerprint, "__CODE_SHA256__").rstrip() for s in codes).encode()
        ).hexdigest()
        == fingerprint
        == m.CODE_SHA256
    )
    assert all(
        i and notebook["cells"][i - 1]["cell_type"] == "markdown"
        for i, c in enumerate(notebook["cells"])
        if c["cell_type"] == "code"
    )
    assert all(
        not c.get("outputs") and c.get("execution_count") is None
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    )
    assert not any(
        word in "\n".join(codes)
        for word in [
            "files.upload(",
            "drive.mount(",
            "RubricSingleEncoderJoint",
            "rubric_bge_features",
        ]
    )
    for source in codes:
        compile(source, "native combined input", "exec")
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"exec", "eval"}
            for node in ast.walk(ast.parse(source))
        )

    def definitions(path):
        return {
            n.name: ast.dump(n)
            for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }

    old_defs = definitions(ROOT / "scripts/final_dual_standard_lr.py")
    new_defs = definitions(ROOT / "scripts/final_combined_rubric_input.py")
    for name in [
        "train_joint",
        "cached_training",
        "joint_loss",
        "selection_score",
        "four_metrics",
        "WeightEMA",
        "make_joint_split",
        "ScalarMix",
        "SingleEncoderJoint",
    ]:
        assert old_defs[name] == new_defs[name], name
    print(
        "PASS 14 native process cells, fingerprint, retained training/metrics/base heads",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="aes-combined-qa-") as directory:
        temp = Path(directory)
        paths = m.download_inputs(temp / "inputs")
        actual = m.validate_dataset(paths["dataset"])
        assert actual.summary["before_cleaning"] == 2690 and len(actual.rows) == 2688
        assert (
            m.make_joint_split(actual)["split_sha256"]
            == "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc"
        )
        real_rubric = m.rubric_excel_descriptors(paths["rubric"].read_bytes())
        cfg = {**m.BASE_CONFIG, "rubric_texts": real_rubric, "input_format": "single_sequence"}
        for role in ["roberta", "bge"]:
            tok = fixture_tokenizer(role)
            maximum, overlap = cfg[role + "_max_length"], cfg[role + "_overlap"]
            question, reference, answer = "SOAL" * 30, "KUNCI" * 200, "JAWABAN" * 300
            chunks, details = m.pair_content_windows(
                answer, (question, reference), tok, maximum, overlap, cfg
            )
            expected = tok(
                "Soal:\n"
                + question
                + "\nKunci jawaban:\n"
                + reference
                + "\nRubrik penilaian:\n"
                + "\n\n".join(real_rubric[name] for name, *_ in m.TRAITS)
                + "\nJawaban siswa:\n"
                + answer,
                add_special_tokens=False,
            )["input_ids"]
            recovered = {}
            for start, chunk, positions in zip(
                details["starts"], chunks, details["all_content_positions"]
            ):
                assert len(chunk["input_ids"]) <= maximum
                for index, position in enumerate(positions):
                    global_index = start + index
                    assert (
                        global_index not in recovered
                        or recovered[global_index] == chunk["input_ids"][position]
                    )
                    recovered[global_index] = chunk["input_ids"][position]
            assert [recovered[i] for i in range(len(expected))] == expected
            assert (
                details["all_tokens_uncovered"]
                == details["rubric_tokens_uncovered"]
                == details["answer_tokens_uncovered"]
                == 0
            )
            for padding in ["left", "right"]:
                tok.padding_side = padding
                batch, mapping, stats = m.pair_batch_windows(
                    [answer, "short"],
                    [(question, reference), ("Q", "K")],
                    tok,
                    "cpu",
                    maximum,
                    overlap,
                    cfg,
                )
                qm, cm = m.prompt_answer_masks(stats, batch["input_ids"].shape[1], padding, "cpu")
                assert qm.any(1).all() and cm.any(1).all()
                assert not (cm & ~batch["attention_mask"].bool()).any()
            print(
                "PASS full question/key/rubric/answer coverage and both padding sides",
                role,
                flush=True,
            )
        assert fixture_tokenizer("roberta").encode(
            "Rubrik", add_special_tokens=False
        ) != fixture_tokenizer("bge").encode("Rubrik", add_special_tokens=False)

        rubric = {name: "rubric " + name for name, *_ in m.TRAITS}
        cfg = {
            **m.BASE_CONFIG,
            "epochs": 2,
            "effective_batch": 4,
            "micro_batch": 1,
            "early_stopping_patience": 1,
            "device": "cpu",
            "output": str(temp / "cache"),
            "rubric_texts": rubric,
            "rubric_descriptors_sha256": "SYNTHETIC",
        }
        rows = [
            dict(
                row_id=f"fixture{i}",
                student=f"s{i}",
                school="synthetic",
                response_number=str(i % 10 + 1),
                question="question",
                reference="reference",
                text=f"answer{i}",
                raw_text=f"answer{i}",
            )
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
                        "Jawaban": "pending one",
                        "Alasan": "fixture",
                    },
                    {
                        "ID_Jawaban": "pending2",
                        "ID_Siswa": "s1",
                        "No_Soal": 10,
                        "Jawaban": "pending two",
                        "Alasan": "fixture",
                    },
                ],
            },
        )
        split = m.make_joint_split(bundle)
        calls = []

        def encoder_factory(configuration, role):
            calls.append(role)
            if role == "bge":
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(991)
                    return TinyEncoder(1024).requires_grad_(False)
            return TinyEncoder(768)

        m.encoder = encoder_factory
        m.tokenizer = lambda configuration, role, **kwargs: fixture_tokenizer(role)
        parent.encoder = encoder_factory
        parent.tokenizer = m.tokenizer
        frozen = torch.nn.functional.normalize(torch.randn(12, 1024), dim=1)
        rubric_vectors = torch.randn(4, 1024)
        for scenario in ["S1", "S2", "S3"]:
            sc = m.configure_scenario(cfg, scenario)
            old = parent.configure_scenario(cfg, scenario)
            for key in [
                "epochs",
                "seed",
                "effective_batch",
                "micro_batch",
                "early_stopping_patience",
                "weight_decay",
                "warmup_ratio",
                "total_loss_weight",
                "organization_loss_ratio",
                "s3_mlp_dropout",
                "simple_dropout",
                "scalar_mix_layers",
                "s3_encoder_lr",
                "head_lr",
            ]:
                assert sc.get(key) == old.get(key), (scenario, key)
            torch.manual_seed(44)
            previous = parent.make_joint_model(old, rubric_vectors)
            previous_rng = torch.get_rng_state()
            torch.manual_seed(44)
            model = m.make_joint_model(sc, None)
            assert torch.equal(previous_rng, torch.get_rng_state())
            for key, value in model.state_dict().items():
                assert key in previous.state_dict() and torch.equal(
                    value, previous.state_dict()[key]
                ), key
            groups = m.joint_optimizer_groups(model, sc)
            assert all(group["name"] != "rubric" for group in groups)
            if scenario == "S2":
                assert model.roberta is None
            else:
                assert {group["name"]: group["lr"] for group in groups}["roberta"] == 5e-6
            assert not any("rubric" in name for name in model.state_dict())
            engine = m.JointEngine(model, bundle, frozen, sc)
            count = []
            hook = (
                None
                if scenario == "S2"
                else model.roberta.register_forward_hook(
                    lambda module, args, out: count.append(out.last_hidden_state)
                )
            )
            model.eval()
            with torch.no_grad():
                prediction = engine.predict([0])
            assert prediction.shape == (1, 5) and np.isfinite(prediction).all()
            if hook:
                hook.remove()
                assert len(count) == 1
            del model, previous
            print(
                "PASS scenario encoder path, retained common weights/RNG, optimizer and single RoBERTa forward",
                scenario,
                flush=True,
            )

        # Verify that changing rubric text changes the BGE cache contract and encoded features.
        sc = m.configure_scenario(cfg, "S2")
        small = m.Bundle(rows[:1], labels[:1], np.arange(1), "SYNTHETIC", {})
        first = m.bge_features(small, sc, temp / "bge-proof")
        changed_cfg = {
            **sc,
            "rubric_texts": {**rubric, "isi": "rubric CHANGED"},
            "rubric_descriptors_sha256": "CHANGED",
        }
        second = m.bge_features(small, changed_cfg, temp / "bge-proof")
        assert len(list((temp / "cache/cache").glob("bge_three_inputs_*.npz"))) == 2
        assert not torch.equal(first, second)
        call_count = len(calls)
        relabeled = m.Bundle(rows[:1], labels[:1] + 100, np.arange(1), "SYNTHETIC", {})
        reused = m.bge_features(relabeled, sc, temp / "bge-proof")
        assert torch.equal(first, reused) and len(calls) == call_count
        print(
            "PASS rubric-aware BGE cache identity and teacher labels excluded from features",
            flush=True,
        )

        namespace = {"__name__": "native_combined_fixture"}
        downloads = []
        fake = types.ModuleType("google.colab")
        fake.files = types.SimpleNamespace(download=lambda path: downloads.append(path))
        calls.clear()

        def before(statement):
            if statement.startswith("ROOT ="):
                namespace["BASE_CONFIG"] = cfg
            if statement.startswith("input_paths = download_inputs"):
                namespace["download_inputs"] = lambda folder: paths
                namespace["validate_dataset"] = lambda path: bundle
            if statement.startswith("rubric_texts = rubric_excel_descriptors"):
                namespace["rubric_excel_descriptors"] = lambda content: rubric
            if statement.startswith("roberta_tokenizer ="):
                namespace["tokenizer"] = lambda configuration, role, **kw: fixture_tokenizer(role)
            if statement.startswith("cfg.update(") and "runtime_versions" in statement:
                namespace["encoder"] = encoder_factory
            if statement.startswith("cfg_S2 ="):
                assert calls and set(calls) == {"roberta"}, calls
                namespace["__S1_roberta_calls"] = calls.count("roberta")
            if statement.startswith("cfg_S3 ="):
                assert "bge" in calls
                assert calls.count("roberta") == namespace["__S1_roberta_calls"]

        namespace["__before"] = before
        cwd = Path.cwd()
        native = temp / "native"
        native.mkdir()
        os.chdir(native)
        try:
            with (
                patch.dict(sys.modules, {"google.colab": fake}),
                patch.object(
                    subprocess,
                    "check_call",
                    side_effect=AssertionError("Unexpected package install"),
                ),
            ):
                for number, source in enumerate(codes):
                    source = source.replace(
                        "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc",
                        split["split_sha256"],
                    )
                    tree = ast.parse(source)
                    body = []
                    for node in tree.body:
                        body += [
                            ast.Expr(
                                value=ast.Call(
                                    func=ast.Name(id="__before", ctx=ast.Load()),
                                    args=[ast.Constant(ast.unparse(node))],
                                    keywords=[],
                                )
                            ),
                            node,
                        ]
                    tree.body = body
                    ast.fix_missing_locations(tree)
                    exec(compile(tree, f"native-process-{number}", "exec"), namespace)
            assert set(namespace["RESULTS"]) == {"S1", "S2", "S3"} and len(downloads) == 1
            for scenario, record in namespace["RESULTS"].items():
                folder = record["folder"]
                assert len(list(folder.glob("fold_*/complete.json"))) == 5
                assert (folder / "refit/complete.json").exists() and (folder / "test.json").exists()
                proof = json.loads((folder / "reports/joint_input_encoding.json").read_text())
                assert proof["encoder_paths"] == (
                    ["roberta"]
                    if scenario == "S1"
                    else ["bge"] if scenario == "S2" else ["roberta", "bge"]
                )
                assert proof["rubric_standalone_encoder_calls"] == 0
                assert not (folder / "reports/rubric_representations_final.npz").exists()
                for filename in ["04_Prediksi_dan_Evaluasi.xlsx", "05_Riwayat_Pelatihan.xlsx"]:
                    book = load_workbook(
                        folder / "reports" / filename, read_only=True, data_only=True
                    )
                    assert (
                        book["Pengecualian Label"].max_row == 3
                        if filename.startswith("04")
                        else book["Parameter Skenario"].max_row == 4
                    )
                    book.close()

            def forbidden(*args, **kwargs):
                raise AssertionError("Cached fit/prediction recomputed")

            with patch.object(namespace["JointEngine"], "predict", forbidden):
                namespace["train_joint"] = forbidden
                for source in codes[9:12]:
                    exec(compile(source, "cached-scenario", "exec"), namespace)
            print("PASS completed CV/refit/TRAIN/TEST reuse", flush=True)
            for path in namespace["download_paths"]:
                assert path.stat().st_size <= 30_000_000
                with zipfile.ZipFile(path) as archive:
                    assert archive.testzip() is None
            comparison = load_workbook(
                namespace["comparison"].parent / "Perbandingan_S1_S2_S3.xlsx", read_only=True
            )
            assert comparison["Ringkasan"].max_row == 10
            comparison.close()
            import shutil

            reconstructed = temp / "reconstructed_s3"
            reconstructed.mkdir()
            for path in namespace["download_paths"]:
                if path.name.startswith("S3_Weights_"):
                    if path.name.endswith("_Index.zip"):
                        with zipfile.ZipFile(path) as archive:
                            archive.extractall(reconstructed)
                    else:
                        shutil.copy2(path, reconstructed / path.name)
            subprocess.run(
                [sys.executable, str(reconstructed / "reconstruct_final.py")], check=True
            )
            saved = torch.load(
                namespace["RESULTS"]["S3"]["folder"] / "refit/model_final_refit.pt",
                map_location="cpu",
                weights_only=True,
            )["state_dict"]
            restored = torch.load(
                reconstructed / "model_final_refit.pt", map_location="cpu", weights_only=True
            )["state_dict"]
            assert saved.keys() == restored.keys()
            assert all(torch.equal(value, restored[key]) for key, value in saved.items())
            print("PASS S3 ScalarMix/head tensors reconstructed exactly", flush=True)
            namespace["bge_features"] = lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("S1 called BGE")
            )
            rec = namespace["RESULTS"]["S1"]
            assert (
                len(
                    namespace["predict_answer"](
                        "new Q", "new K", "new A", rec["cfg"], None, rec["folder"]
                    )
                )
                == 5
            )
            print(
                "PASS all14native cells,15CV+3refits+3TEST,Excel/ZIP/comparison/S1 inference",
                flush=True,
            )
        finally:
            os.chdir(cwd)
    print("ALL CHECKS PASSED — synthetic CPU fixtures", flush=True)


if __name__ == "__main__":
    main()
