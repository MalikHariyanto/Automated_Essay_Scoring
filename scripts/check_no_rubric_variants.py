"""CPU integration checks: both native notebooks, gradients, reports and one ZIP."""

import ast, hashlib, importlib, io, json, os, shutil, subprocess, sys, tempfile, types, zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.update(USE_TF="0", USE_FLAX="0", HF_HOME="/tmp/aes-combined-input-hf")
import nbformat
import numpy as np
import torch
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_no_rubric_variants import NAMES, build
from check_readable_aes import fixture_tokenizer
import check_readable_aes as prior_checks

torch.set_num_threads(2)


class TinyEncoder(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=width, num_hidden_layers=4)
        self.embedding = torch.nn.Embedding(256, width)
        self.scales = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.ones(width) * (0.7 + i / 10)) for i in range(4)]
        )

    def forward(self, input_ids, attention_mask=None, **unused):
        x = self.embedding(input_ids)
        m = attention_mask.unsqueeze(-1)
        x = x + (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        states = [x]
        for w in self.scales:
            x = torch.tanh(x * w)
            states.append(x)
        return types.SimpleNamespace(last_hidden_state=x, hidden_states=tuple(states))


def fixture(m, directory):
    rows = [
        dict(
            row_id=f"fixture{i}",
            student=f"s{i}",
            school="synthetic",
            response_number=str(i % 10 + 1),
            question="Soal pangan",
            reference="Kunci pangan",
            text=f"Jawaban pangan {i}",
            raw_text=f"Jawaban pangan {i}",
        )
        for i in range(12)
    ]
    labels = np.array(
        [[i % 5, i % 3, (i // 2) % 3, (i // 3) % 3] for i in range(12)], np.float32
    )
    bundle = m.Bundle(
        rows,
        labels,
        np.arange(12),
        "SYNTHETIC",
        dict(
            before_cleaning=12,
            after_cleaning=12,
            students_retained=12,
            excluded_records=[],
        ),
    )
    cfg = {
        **m.BASE_CONFIG,
        "epochs": 2,
        "early_stopping_patience": 1,
        "effective_batch": 4,
        "micro_batch": 1,
        "device": "cpu",
        "roberta_max_length": 64,
        "bge_max_length": 80,
        "roberta_overlap": 16,
        "bge_overlap": 16,
        "output": str(directory / "cache"),
        "rubric_texts": {n: "SENTINEL RUBRIC NEVER ENCODED" for n, *_ in m.TRAITS},
        "rubric_descriptors_sha256": "SYNTHETIC",
    }
    return bundle, cfg, m.make_joint_split(bundle)


def main():
    before = {
        i: (ROOT / "skripsi_final/notebook" / name).read_bytes()
        for i, name in NAMES.items()
    }
    build()
    assert all(
        before[i] == (ROOT / "skripsi_final/notebook" / name).read_bytes()
        for i, name in NAMES.items()
    )
    modules = [importlib.import_module(f"final_no_rubric_kode{i}") for i in [1, 2]]
    # Real tokenizer wrapper regression and random Hugging Face RoBERTa forward/backward.
    prior_checks.m = modules[0]
    prior_checks.check_roberta_window_template()
    old = ast.parse((ROOT / "scripts/final_readable_aes.py").read_text())
    olddefs = {
        n.name: ast.dump(n, include_attributes=False)
        for n in old.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }
    with tempfile.TemporaryDirectory(prefix="aes-linear-qa-") as tmp:
        temp = Path(tmp)
        paths = {
            k: ROOT / "skripsi_final/input" / v["file"]
            for k, v in modules[0].INPUT_FILES.items()
        }
        real = modules[0].validate_dataset(paths["dataset"])
        splitreal = modules[0].make_joint_split(real)
        assert len(real.rows) == 2690 and int((real.y == 0).any(1).sum()) == 2
        assert (
            splitreal["split_sha256"]
            == "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d"
        )
        assert len(splitreal["development"]) == 2130 and len(splitreal["test"]) == 560
        modules[0].validate_rubric_categories(
            modules[0].rubric_excel_descriptors(paths["rubric"].read_bytes())
        )
        print("PASS real 2690 labels, official rubric zero, fixed split42", flush=True)
        initial = []
        for variant, m in enumerate(modules, 1):
            nb = nbformat.read(
                ROOT / "skripsi_final/notebook" / NAMES[variant], as_version=4
            )
            nbformat.validate(nb)
            codes = [c.source for c in nb.cells if c.cell_type == "code"]
            assert len(codes) == 14
            canonical = "\n\n".join(s.rstrip() for s in codes).replace(
                m.CODE_SHA256, "__CODE_SHA256__"
            )
            assert hashlib.sha256(canonical.encode()).hexdigest() == m.CODE_SHA256
            for code in codes:
                tree = ast.parse(code)
                assert not any(
                    isinstance(n, ast.Call)
                    and (
                        getattr(n.func, "id", "") in ["exec", "eval"]
                        or getattr(n.func, "attr", "").lower() == "sigmoid"
                    )
                    for n in ast.walk(tree)
                )
            defs = {
                n.name: ast.dump(n, include_attributes=False)
                for n in ast.parse(
                    (ROOT / f"scripts/final_no_rubric_kode{variant}.py").read_text()
                ).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            }
            for name in [
                "make_joint_split",
                "WeightEMA",
                "selection_score",
                "category_values",
                "gwet_ac2",
            ]:
                assert defs[name] == olddefs[name], name
            calls = []
            providers = []

            def encoder(cfg, role):
                calls.append(role)
                model = TinyEncoder(768 if role == "roberta" else 1024)
                if role == "bge":
                    model.requires_grad_(False)
                    providers.append(model)
                return model

            m.encoder = encoder
            m.tokenizer = lambda cfg, role: fixture_tokenizer(role)
            if hasattr(m, "_FROZEN_BGE_SERVICE"):
                del m._FROZEN_BGE_SERVICE
            bundle, cfg, split = fixture(m, temp / f"v{variant}")
            tok = fixture_tokenizer("roberta")
            # Rubric descriptors/teacher labels cannot influence encoded input.
            a, d = m.pair_content_windows(
                bundle.rows[0]["text"],
                ("Soal pangan", "Kunci pangan"),
                tok,
                64,
                16,
                cfg,
            )
            b, e = m.pair_content_windows(
                bundle.rows[0]["text"],
                ("Soal pangan", "Kunci pangan"),
                tok,
                64,
                16,
                {**cfg, "rubric_texts": {"wrong": "CHANGED"}},
            )
            assert a == b and d == e and d["rubric_tokens"] == 0
            long = "x" * 260
            for role, maximum in [("roberta", 64), ("bge", 80)]:
                rt = fixture_tokenizer(role)
                windows, detail = m.pair_content_windows(
                    long, ("q" * 120, "k" * 120), rt, maximum, 16, cfg
                )
                assert (
                    detail["all_tokens_uncovered"] == 0
                    and detail["answer_tokens_uncovered"] == 0
                )
                assert max(len(w["input_ids"]) for w in windows) <= maximum
                for side in ["left", "right"]:
                    rt.padding_side = side
                    pack, mapping, details = m.pair_batch_windows(
                        ["a", "a" * 130],
                        [("question", "key")] * 2,
                        rt,
                        "cpu",
                        maximum,
                        16,
                        cfg,
                    )
                    qm, am = m.student_answer_masks(
                        details, pack["input_ids"].shape[1], side, "cpu"
                    )
                    assert not ((qm | am) & ~pack["attention_mask"].bool()).any()
            print(
                "PASS no rubric tokens, own tokenizer roles, full windows and both padding sides",
                variant,
                flush=True,
            )
            models = []
            firststates = {}
            for scenario in m.SCENARIOS:
                sc = m.configure_scenario(cfg, scenario)
                torch.manual_seed(42)
                model = m.make_joint_model(sc, None)
                rng = torch.get_rng_state().clone()
                firststates[scenario] = (
                    {
                        k: v.clone()
                        for k, v in model.state_dict().items()
                        if not k.startswith("fusion.")
                    },
                    rng,
                )
                assert len(model.trait_heads) == 4 and not hasattr(model, "total_head")
                branches = [
                    set(map(id, h.parameters())) for h in model.trait_heads.values()
                ]
                assert all(
                    not x & y for i, x in enumerate(branches) for y in branches[i + 1 :]
                )
                for head in model.trait_heads.values():
                    assert (
                        isinstance(head[1], torch.nn.GELU)
                        and head[3].out_features == 1
                        and head[0].out_features == 256
                    )
                assert sum(
                    p.numel() for n, p in model.named_parameters() if "scalar_mix" in n
                ) == (40 if scenario == "S3" else 20)
                groups = m.joint_optimizer_groups(model, sc)
                assert {id(p) for g in groups for p in g["params"]} == {
                    id(p) for p in model.parameters() if p.requires_grad
                }
                model.eval()
                engine = m.JointEngine(model, bundle, None, sc)
                # Open zero-initialized residual gates so all query gradients can be tested.
                with torch.no_grad():
                    model.prompt_residual.weight.normal_(std=0.01)
                    model.trait_residual.weight.normal_(std=0.01)
                    if hasattr(model, "fusion"):
                        model.fusion.alpha.fill_(0.1)
                pred = engine.forward([0, 1])
                assert pred.shape == (2, 4) and torch.isfinite(pred).all()
                loss, _ = m.joint_loss(pred, torch.ones_like(pred), None, sc, None)
                loss.backward()
                for role in ["roberta", "bge"]:
                    pool = getattr(model, role + "_pooling", None)
                    if pool is not None:
                        assert all(
                            any(
                                p.grad is not None and torch.count_nonzero(p.grad)
                                for p in pool.queries[name].parameters()
                            )
                            for name, *_ in m.TRAITS
                        )
                        assert all(
                            p.grad is not None and torch.isfinite(p.grad).all()
                            for p in pool.parameters()
                        )
                assert all(
                    p.grad is None
                    for provider in providers
                    for p in provider.parameters()
                )
                with torch.no_grad():
                    for h in model.trait_heads.values():
                        h[3].weight.zero_()
                        h[3].bias.fill_(1.5)
                unbounded = engine.predict([0])
                assert unbounded[0, 0] > 4 and unbounded[0, 1] > 2
                del model, engine
            initial.append(firststates)
            print(
                "PASS four independent linear heads, all-trait attention gradients, frozen BGE, unbounded continuous scores",
                variant,
                flush=True,
            )
            # Explicit alpha=0 parity and learnable LMF residual.
            if variant == 2:
                layer = m.ResidualLowRankFusion().eval()
                r = torch.randn(2, 4, 768)
                b = torch.randn(2, 4, 256)
                assert torch.equal(layer(r, b), torch.cat([r, b], -1))
                before_factor = layer.bge_factor.detach().clone()
                opt = torch.optim.SGD(layer.parameters(), lr=0.01)
                for step in range(2):
                    opt.zero_grad()
                    layer(r, b).square().mean().backward()
                    assert layer.alpha.grad is not None and torch.count_nonzero(
                        layer.alpha.grad
                    )
                    opt.step()
                assert not torch.equal(before_factor, layer.bge_factor)
                print(
                    "PASS LMF zero-alpha concat parity and factors learn after alpha opens",
                    flush=True,
                )
            # Metric units and macro definition, no clipping continuous values.
            met = m.four_metrics(np.array([0, 2]), np.array([-1, 3]), 0, 2)
            assert met["RMSE"] == 1 and met["RMSE Normalisasi"] == 0.5
            native_dir = temp / f"native{variant}"
            native_dir.mkdir()
            namespace = {"__name__": "native_linear_test"}
            downloads = []
            fake = types.ModuleType("google.colab")
            fake.files = types.SimpleNamespace(download=lambda p: downloads.append(p))
            mounts = []
            fake.drive = types.SimpleNamespace(
                mount=lambda path, force_remount=False: mounts.append(
                    (path, force_remount)
                )
            )

            def drive_path(path):
                return (
                    temp / "mounted-drive"
                    if str(path) == "/content/drive/MyDrive/AES_Empat_Trait_Linear"
                    else Path(path)
                )

            with (
                patch.dict(sys.modules, {"google.colab": fake}),
                patch.object(m, "Path", drive_path),
            ):
                drive_folder = m.prepare_run_folder("smoke")
            assert drive_folder == temp / "mounted-drive/smoke" and mounts == [
                ("/content/drive", False)
            ]
            resuming = False

            def before(statement):
                if statement.startswith("ROOT ="):
                    namespace["BASE_CONFIG"] = {**cfg, "architecture_variant": variant}
                    namespace["prepare_run_folder"] = (
                        lambda name: native_dir / "Drive" / name
                    )
                if statement.startswith("input_paths = download_inputs"):

                    def inputs(folder):
                        folder.mkdir(parents=True, exist_ok=True)
                        for p in paths.values():
                            shutil.copy2(p, folder / p.name)
                        return paths

                    namespace["download_inputs"] = inputs
                    namespace["validate_dataset"] = lambda path: bundle
                if statement.startswith("roberta_tokenizer ="):
                    namespace["tokenizer"] = (
                        lambda config, role, **kw: fixture_tokenizer(role)
                    )
                if (
                    statement.startswith("cfg.update(")
                    and "runtime_versions" in statement
                ):
                    namespace["encoder"] = encoder
                if statement.startswith("cfg_S2 =") and not resuming:
                    assert calls.count("roberta") > 0
                if statement.startswith("cfg_S1 =") and resuming:
                    namespace["train_joint"] = forbidden

            namespace["__before"] = before
            cwd = Path.cwd()
            os.chdir(native_dir)
            calls.clear()
            try:
                with (
                    patch.dict(sys.modules, {"google.colab": fake}),
                    patch.object(
                        subprocess,
                        "check_call",
                        side_effect=AssertionError("unexpected install"),
                    ),
                ):
                    for number, code in enumerate(codes):
                        code = code.replace(
                            "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d",
                            split["split_sha256"],
                        )
                        tree = ast.parse(code)
                        body = []
                        for node in tree.body:
                            body.extend(
                                [
                                    ast.Expr(
                                        ast.Call(
                                            ast.Name("__before", ast.Load()),
                                            [ast.Constant(ast.unparse(node))],
                                            [],
                                        )
                                    ),
                                    node,
                                ]
                            )
                        tree.body = body
                        ast.fix_missing_locations(tree)
                        exec(
                            compile(tree, f"variant{variant}-native{number}", "exec"),
                            namespace,
                        )
                assert (
                    set(namespace["RESULTS"]) == set(m.SCENARIOS)
                    and len(downloads) == 1
                )
                for scenario, record in namespace["RESULTS"].items():
                    folder = record["folder"]
                    assert len(list(folder.glob("fold_*/complete.json"))) == 5
                    for checkpoint in folder.glob("fold_*/model_fold_terbaik.pt"):
                        payload = torch.load(
                            checkpoint, map_location="cpu", weights_only=True
                        )
                        assert (
                            payload["best_epoch"] >= 1
                            and payload["inference_weights"] == "ema"
                        )
                        assert not any(
                            "total_head" in key for key in payload["state_dict"]
                        )
                    assert len(list(folder.glob("fold_*/model_fold_terbaik.pt"))) == 5
                    proof = json.loads(
                        (folder / "reports/joint_input_encoding.json").read_text()
                    )
                    assert (
                        proof["output_count"] == 4
                        and not proof["rubric_in_encoder"]
                        and proof["order"] == ["question", "reference", "answer"]
                    )
                    assert proof["encoder_paths"] == (
                        ["roberta"]
                        if scenario == "S1"
                        else ["bge"] if scenario == "S2" else ["roberta", "bge"]
                    )
                    with np.load(folder / "test.npz") as saved:
                        assert saved["prediction"].shape == (len(split["test"]), 4)
                    wb = load_workbook(
                        folder / "reports/04_Prediksi_dan_Evaluasi.xlsx", data_only=True
                    )
                    assert (
                        wb["Semua Jawaban"].max_row == 13
                        and "Distribusi Skor" in wb
                        and "Matriks Kesalahan" in wb
                    )
                    assert not any("Subtotal" in x for x in wb.sheetnames)
                    table = list(wb["Metrik per Trait"].values)
                    columns = {key: i for i, key in enumerate(table[0])}
                    summary = list(wb["Ringkasan"].values)
                    scs = {key: i for i, key in enumerate(summary[0])}
                    for row in summary[1:]:
                        matching = [
                            v
                            for v in table[1:]
                            if v[columns["Tahap"]] == row[scs["Tahap"]]
                        ]
                        assert len(matching) == 4
                        for metric in ["RMSE (poin)", "Pearson", "QWK", "Gwet AC2"]:
                            values = [v[columns[metric]] for v in matching]
                            if all(v is not None for v in values):
                                assert abs(row[scs[metric]] - np.mean(values)) < 1e-8
                            else:
                                assert row[scs[metric]] is None
                    wb.close()
                    wb = load_workbook(
                        folder / "reports/05_Riwayat_Pelatihan.xlsx",
                        read_only=True,
                        data_only=True,
                    )
                    assert (
                        wb["Ringkasan Pelatihan"].max_row == 7
                        and wb["Riwayat CV"].max_row > 5
                    )
                    wb.close()
                with zipfile.ZipFile(namespace["final_archive"]) as z:
                    assert z.testzip() is None and not any(
                        n.endswith(".zip") for n in z.namelist()
                    )
                    assert (
                        len(
                            [
                                name
                                for name in z.namelist()
                                if name.endswith("model_fold_terbaik.pt")
                            ]
                        )
                        == 15
                    )
                    manifest = json.loads(z.read("Daftar_File.json"))
                    for rec in manifest["files"]:
                        assert (
                            hashlib.sha256(z.read(rec["file"])).hexdigest()
                            == rec["sha256"]
                        )
                    for scenario in m.SCENARIOS:
                        name = scenario + "/refit/model_final_refit.pt"
                        saved = torch.load(
                            io.BytesIO(z.read(name)),
                            map_location="cpu",
                            weights_only=True,
                        )
                        assert not any("total_head" in k for k in saved["state_dict"])

                def forbidden(*a, **k):
                    raise AssertionError("completed fit/prediction recomputed")

                namespace["train_joint"] = forbidden
                with patch.object(namespace["JointEngine"], "predict", forbidden):
                    for code in codes[9:12]:
                        exec(compile(code, "reuse", "exec"), namespace)
                # Simulate a fresh kernel: recreate every definition and data object,
                # then require all completed folds/refits/predictions to be reused.
                resuming = True
                namespace = {"__name__": "fresh_kernel", "__before": before}
                calls.clear()
                with (
                    patch.dict(sys.modules, {"google.colab": fake}),
                    patch.object(
                        subprocess,
                        "check_call",
                        side_effect=AssertionError("unexpected install"),
                    ),
                ):
                    for number, code in enumerate(codes[:12]):
                        code = code.replace(
                            "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d",
                            split["split_sha256"],
                        )
                        tree = ast.parse(code)
                        body = []
                        for node in tree.body:
                            body += [
                                ast.Expr(
                                    ast.Call(
                                        ast.Name("__before", ast.Load()),
                                        [ast.Constant(ast.unparse(node))],
                                        [],
                                    )
                                ),
                                node,
                            ]
                        tree.body = body
                        ast.fix_missing_locations(tree)
                        exec(
                            compile(tree, f"fresh-kernel-{variant}-{number}", "exec"),
                            namespace,
                        )
                assert not calls and set(namespace["RESULTS"]) == set(m.SCENARIOS)
                print(
                    "PASS Drive path/mount, best EMA weights every fold and fresh-kernel reconnect without retraining",
                    variant,
                    flush=True,
                )
                print(
                    "PASS native14cells/15CV+3refit+3TEST, four-column caches, Excel macro/diagnostics, one ZIP/download and completed-fit reuse",
                    variant,
                    flush=True,
                )
            finally:
                os.chdir(cwd)
        for scenario in modules[0].SCENARIOS:
            one, rng1 = initial[0][scenario]
            two, rng2 = initial[1][scenario]
            assert (
                one.keys() == two.keys()
                and all(torch.equal(v, two[k]) for k, v in one.items())
                and torch.equal(rng1, rng2)
            )
        print(
            "PASS shared component initial weights/RNG identical between both variants",
            flush=True,
        )
    print(
        "ALL CHECKS PASSED: synthetic CPU integration and real-source data checks; no pretrained GPU performance claim",
        flush=True,
    )


if __name__ == "__main__":
    main()
