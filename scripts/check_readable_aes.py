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
import final_readable_aes as m
import final_combined_rubric_input as parent

parent.TRAITS = m.TRAITS
parent.JOINT_MIN = m.JOINT_MIN
parent.JOINT_SPAN = m.JOINT_SPAN
parent.SCORE_SPAN = m.SCORE_SPAN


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


def check_readable_style():
    import pandas as pd

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "StyleTest.xlsx"
        table = pd.DataFrame(
            [
                {
                    "Jawaban": "=teks asli",
                    "Isi guru": 0,
                    "Isi prediksi": 0.7,
                    "Isi kategori": 1,
                    "Isi selisih absolut": 0.7,
                    "Isi benar": False,
                    "Benar (%)": 81.25,
                    "QWK": None,
                }
            ]
        )
        m.write_workbook(path, {"Prediksi": table, "Tabel Kosong": pd.DataFrame()})
        book = load_workbook(path)
        sheet = book["Prediksi"]
        columns = {cell.value: cell.column for cell in sheet[1]}

        def cell(name):
            return sheet.cell(2, columns[name])

        assert cell("Jawaban").font.bold
        assert cell("Isi prediksi").font.color.rgb == "00A02E2E"
        assert cell("Jawaban").data_type == "s" and cell("Jawaban").value == "'=teks asli"
        assert cell("Isi benar").value == "Tidak"
        assert cell("Benar (%)").value == 81.25 and cell("Benar (%)").number_format == '0.00"%"'
        assert cell("QWK").value is None and sheet.freeze_panes == "A2"
        assert book["Tabel Kosong"]["A1"].value == "Keterangan"
        book.close()
    print(
        "PASS readable styling, wrong prediction highlights, literal percentages, blank NA, safe text and empty tables",
        flush=True,
    )


def check_roberta_window_template():
    from transformers import (
        RobertaTokenizerFast,
        XLMRobertaTokenizerFast,
        RobertaConfig,
        RobertaModel,
    )

    torch.set_num_threads(2)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4, "word": 5}
    cfg = {**m.BASE_CONFIG, "rubric_texts": {name: "word " * 10 for name, *_ in m.TRAITS}}
    for cls, limit in [(RobertaTokenizerFast, 512), (XLMRobertaTokenizerFast, 1024)]:
        for with_processor in [False, True]:
            backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
            backend.pre_tokenizer = pre_tokenizers.Whitespace()
            if with_processor:
                backend.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
            tok = cls(
                tokenizer_object=backend,
                bos_token="<s>",
                cls_token="<s>",
                eos_token="</s>",
                sep_token="</s>",
                pad_token="<pad>",
                unk_token="<unk>",
                mask_token="<mask>",
                model_max_length=100000,
            )
            backend_count = tok.num_special_tokens_to_add(False)
            wrapper_count = len(tok.build_inputs_with_special_tokens([]))
            assert wrapper_count == 2
            if not with_processor:
                assert backend_count == 0
                try:
                    parent.pair_content_windows(
                        "word " * 1200, ("word " * 5, "word " * 5), tok, limit, 128, cfg
                    )
                except ValueError as error:
                    assert str(error) == "Template tokenizer tidak konsisten."
                else:
                    raise AssertionError("Old bug not reproduced")
            chunks, detail = m.pair_content_windows(
                "word " * 1200, ("word " * 5, "word " * 5), tok, limit, 128, cfg
            )
            assert detail["capacity"] == limit - 2 and detail["all_tokens_uncovered"] == 0
            assert all(len(c["input_ids"]) <= limit for c in chunks)
            assert all(c["input_ids"][0] == 0 and c["input_ids"][-1] == 2 for c in chunks)
            ids = []
            for start, chunk, positions in zip(
                detail["starts"], chunks, detail["all_content_positions"]
            ):
                content = [chunk["input_ids"][i] for i in positions]
                if not ids:
                    ids = content
                else:
                    assert ids[start : start + 128] == content[:128]
                    ids.extend(content[128:])
            assert len(ids) == detail["content_tokens"]
            if cls is RobertaTokenizerFast:
                small = RobertaModel(
                    RobertaConfig(
                        vocab_size=6,
                        hidden_size=16,
                        num_hidden_layers=1,
                        num_attention_heads=2,
                        intermediate_size=32,
                        max_position_embeddings=514,
                        pad_token_id=1,
                        bos_token_id=0,
                        eos_token_id=2,
                    ),
                    add_pooling_layer=False,
                )
                values = torch.tensor([chunks[0]["input_ids"]])
                result = small(
                    input_ids=values, attention_mask=torch.ones_like(values)
                ).last_hidden_state
                result.square().mean().backward()
                assert any(p.grad is not None for p in small.parameters())
                del small
    print(
        "PASS old failure reproduced; actual RobertaTokenizerFast/XLMRobertaTokenizerFast wrappers, both backend templates, full coverage and random RoBERTa forward/backward",
        flush=True,
    )


def main():
    check_roberta_window_template()
    check_readable_style()
    torch.set_num_threads(2)
    notebook_path = ROOT / "skripsi_final/notebook/AES_Final_Empat_Trait_Laporan_Sederhana.ipynb"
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

    old_defs = definitions(ROOT / "scripts/final_combined_rubric_input.py")
    new_defs = definitions(ROOT / "scripts/final_readable_aes.py")
    for name in [
        "cached_training",
        "four_metrics",
        "WeightEMA",
        "ScalarMix",
        "MultiTraitModel",
        "PromptAwareHeads",
        "FusionJoint",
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
        assert actual.summary["before_cleaning"] == 2690 and len(actual.rows) == 2690
        assert (
            m.make_joint_split(actual)["split_sha256"]
            == "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d"
        )
        assert m.BASE_CONFIG["seed"] == 42
        assert m.make_joint_split(actual)["seed"] == 42
        assert len(m.make_joint_split(actual)["development"]) == 2130
        assert len(m.make_joint_split(actual)["test"]) == 560
        assert int((actual.y == 0).any(1).sum()) == 2
        assert not actual.summary["excluded_records"]
        original = load_workbook(paths["dataset"], read_only=True, data_only=True)
        records = list(original["Sheet1"].values)
        columns = {name: i for i, name in enumerate(records[0])}
        source = {row[columns["ID_Jawaban"]]: row for row in records[1:] if row[0] is not None}
        for row, label in zip(actual.rows, actual.y):
            assert row["raw_text"] == source[row["row_id"]][columns["Jawaban"]]
            assert label.tolist() == [
                source[row["row_id"]][columns[column]] for _, column, *_ in m.TRAITS
            ]
        original.close()
        real_rubric = m.rubric_excel_descriptors(paths["rubric"].read_bytes())
        m.validate_rubric_categories(real_rubric)
        target = np.array([[0, 0, 0, 0, 0], [4, 2, 2, 2, 10]], dtype=np.float32)
        prediction = target + np.array([0.4, 0.2, 0.2, 0.2, 0])
        baseline = m.selection_score(target, prediction)
        assert abs(baseline - 0.1) < 1e-7
        prediction[:, 4] += 10000
        assert m.selection_score(target, prediction) == baseline
        prediction[:, 0] += 1
        assert m.selection_score(target, prediction) > baseline
        assert m.category_values([0, 0.1], 0, 4).tolist() == [0, 0]
        print(
            "PASS all source labels/text retained, valid zero categories and subtotal-independent criterion",
            flush=True,
        )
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

        rubric = {
            name: name + "\n" + "\n".join(f"Skor {i}: uraian" for i in range(lo, hi + 1))
            for name, _, lo, hi in m.TRAITS
        }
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
            [[i % 5, i % 3, (i // 2) % 3, (i // 3) % 3] for i in range(12)],
            np.float32,
        )
        bundle = m.Bundle(
            rows,
            labels,
            np.arange(12),
            "SYNTHETIC",
            {
                "before_cleaning": 12,
                "after_cleaning": 12,
                "students_retained": 12,
                "excluded_records": [],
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
        sc = m.configure_scenario(cfg, "S1")
        gold = m.raw_joint_targets(bundle, [1])
        counter = []

        def validation_fixture(engine, indices):
            assert list(indices) == [1]
            counter.append(1)
            value = gold.copy()
            value[:, :4] += 0.1 * len(counter) * m.SCORE_SPAN
            value[:, 4] += 100 if len(counter) == 1 else 0
            return value

        with patch.object(m.JointEngine, "predict", validation_fixture):
            _, _, info = m.train_joint(bundle, [0], [1], frozen, sc, None, 3, 42)
        assert info["best_epoch"] == 1 and info["epochs_completed"] == 2
        assert len(counter) == 2
        assert "validation_normalized_RMSE_4traits" in info["history"][0]
        print(
            "PASS actual best-epoch/early-stop ignores improving subtotal when four traits worsen",
            flush=True,
        )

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
            torch.manual_seed(42)
            previous = parent.make_joint_model(old, rubric_vectors)
            previous_rng = torch.get_rng_state()
            torch.manual_seed(42)
            model = m.make_joint_model(sc, None)
            if scenario == "S3":
                assert torch.equal(previous_rng, torch.get_rng_state())
            for key, value in model.state_dict().items():
                if scenario == "S3" or key.startswith(("roberta.", "norm.")):
                    assert key in previous.state_dict() and torch.equal(
                        value, previous.state_dict()[key]
                    ), key
            if scenario != "S3":
                assert sc["single_encoder_architecture"] == "four_independent_trait_mlps_v1"
                assert list(model.trait_heads) == [name for name, *_ in m.TRAITS]
                branches = [set(map(id, head.parameters())) for head in model.trait_heads.values()]
                assert all(not a & b for i, a in enumerate(branches) for b in branches[i + 1 :])
                assert not set.union(*branches) & set(map(id, model.total_head.parameters()))
                for head in model.trait_heads.values():
                    layers = [module for module in head if isinstance(module, torch.nn.Linear)]
                    assert [(layer.in_features, layer.out_features) for layer in layers] == [
                        (768 if scenario == "S1" else 1024, 256),
                        (256, 1),
                    ]
                model.eval()
                isolated = m.JointEngine(model, bundle, frozen, sc)
                for index, (name, *_) in enumerate(m.TRAITS):
                    model.zero_grad(set_to_none=True)
                    isolated.forward([0])[:, index].sum().backward()
                    assert any(
                        p.grad is not None and torch.count_nonzero(p.grad)
                        for p in model.trait_heads[name].parameters()
                    )
                    for other, head in model.trait_heads.items():
                        if other != name:
                            assert all(
                                p.grad is None or not torch.count_nonzero(p.grad)
                                for p in head.parameters()
                            )
                    assert all(
                        p.grad is None or not torch.count_nonzero(p.grad)
                        for p in model.total_head.parameters()
                    )
                model.zero_grad(set_to_none=True)
                print(
                    "PASS four disjoint trait MLPs, preserved dimensions and isolated per-trait gradients",
                    scenario,
                    flush=True,
                )
            else:
                heads = list(model.head.heads.values())
                assert [head[3].out_features for head in heads] == [5, 3, 3, 3]
                assert all(head[0].in_features == 1024 and head[0].out_features == 64 for head in heads)
                head_ids = [set(map(id, head.parameters())) for head in heads]
                assert all(not a & b for i, a in enumerate(head_ids) for b in head_ids[i + 1 :])
                assert sum(p.numel() for p in model.scalar_mix.parameters()) == 20
                assert all(p.requires_grad for p in model.roberta.parameters())
                # A trained residual must let one trait depend on the other three.
                states = [torch.randn(2, 64, requires_grad=True) for _ in range(4)]
                with torch.no_grad():
                    model.head.trait_residual.weight.copy_(torch.eye(64))
                model.head.finish(states)[:, 0].sum().backward()
                assert all(state.grad is not None and torch.count_nonzero(state.grad) for state in states)
                print("PASS S3 four separate categorical heads, 20 ScalarMix parameters and cross-trait gradient path", flush=True)
            groups = m.joint_optimizer_groups(model, sc)
            grouped = [id(p) for group in groups for p in group["params"]]
            assert len(grouped) == len(set(grouped))
            assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}
            decoder_count = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("roberta."))
            assert decoder_count == {"S1": 987141, "S2": 1315333, "S3": 892451}[scenario]
            print("PASS complete optimizer coverage and non-encoder parameter count", scenario, decoder_count, flush=True)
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

                def fixture_inputs(folder):
                    folder.mkdir(parents=True, exist_ok=True)
                    import shutil

                    for path in paths.values():
                        shutil.copy2(path, folder / path.name)
                    return paths

                namespace["download_inputs"] = fixture_inputs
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
                        "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d",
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
                        book["Semua Jawaban"].max_row == 13
                        if filename.startswith("04")
                        else book["Ringkasan Pelatihan"].max_row == 7
                    )
                    book.close()

            def forbidden(*args, **kwargs):
                raise AssertionError("Cached fit/prediction recomputed")

            with patch.object(namespace["JointEngine"], "predict", forbidden):
                namespace["train_joint"] = forbidden
                for source in codes[9:12]:
                    exec(compile(source, "cached-scenario", "exec"), namespace)
            print("PASS completed CV/refit/TRAIN/TEST reuse", flush=True)
            assert downloads == [str(namespace["final_archive"])]
            archive_path = namespace["final_archive"]
            with zipfile.ZipFile(archive_path) as archive:
                assert archive.testzip() is None
                assert not any(name.endswith(".zip") for name in archive.namelist())
                assert "Ringkasan_Penelitian.xlsx" in archive.namelist()
                assert "Data_dan_Cache/input/Dataset_AES.xlsx" in archive.namelist()
                assert "Data_dan_Cache/input/Rubrik_AES.xlsx" in archive.namelist()
                proof = json.loads(archive.read("Daftar_File.json"))
                for record in proof["files"]:
                    assert (
                        hashlib.sha256(archive.read(record["file"])).hexdigest() == record["sha256"]
                    )
                for scenario in m.SCENARIOS:
                    weight_name = scenario + "/refit/model_final_refit.pt"
                    import io

                    restored = torch.load(
                        io.BytesIO(archive.read(weight_name)), map_location="cpu", weights_only=True
                    )["state_dict"]
                    saved = torch.load(
                        namespace["RESULTS"][scenario]["folder"] / "refit/model_final_refit.pt",
                        map_location="cpu",
                        weights_only=True,
                    )["state_dict"]
                    assert restored.keys() == saved.keys()
                    assert all(torch.equal(value, restored[key]) for key, value in saved.items())
            comparison = load_workbook(namespace["comparison"], read_only=True, data_only=True)
            assert comparison["Ringkasan"].max_row == 10
            assert comparison["Skenario"].max_row == 4
            assert comparison["Ringkasan Pelatihan"].max_row == 19
            comparison.close()
            for scenario, record in namespace["RESULTS"].items():
                book = load_workbook(
                    record["folder"] / "reports/04_Prediksi_dan_Evaluasi.xlsx", data_only=True
                )
                table = list(book["Metrik per Trait"].values)
                assert len(table) == 13 and all(row[1] != "Subtotal" for row in table[1:])
                for row in book["Ringkasan"].iter_rows(min_row=2, values_only=True):
                    stage = row[0]
                    matching = [r for r in table[1:] if r[0] == stage]
                    for offset in range(4):
                        values = [r[2 + offset] for r in matching]
                        if all(v is not None for v in values):
                            assert abs(row[1 + offset] - sum(values) / 4) < 1e-12
                assert book["Semua Jawaban"].max_row == 13
                assert "Pemeriksaan Label" not in book.sheetnames
                book.close()
            print(
                "PASS one ZIP, one download, all weights exact, manifest, readable sheets and four-trait means",
                flush=True,
            )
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
