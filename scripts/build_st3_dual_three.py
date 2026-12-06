"""Generate a native ST3 comparison; leave historical ST2/ST3 notebooks untouched."""

import ast
import hashlib
import json
from pathlib import Path
import black
from build_st1_single_rubric_notebook import SETUP
from process_notebook_layout import st3_process_layout

ROOT = Path(__file__).resolve().parents[1]
NAME = "AES_ST3_Dual_Rubrik_S1S2S3.ipynb"
PARENT = "2e01dc510552b0a585e4e8b77249df2ac9920b03"


def formatted(value):
    return black.format_str(value, mode=black.Mode(line_length=100))


def build(sigmoid=False):
    notebook_name = NAME.replace(".ipynb", "_Sigmoid.ipynb") if sigmoid else NAME
    source = ast.parse((ROOT / "scripts/single_rubric_st2.py").read_text())
    extra = ast.parse((ROOT / "scripts/st3_dual_sections.py").read_text())
    overrides = {n.name: n for n in extra.body if isinstance(n, ast.FunctionDef)}
    keep = {
        "digest",
        "identity",
        "dump",
        "download_inputs",
        "clean",
        "Bundle",
        "content_windows",
        "mean_by_essay",
        "context_token_ids",
        "reference_context_positions",
        "pair_content_windows",
        "pair_batch_windows",
        "answer_token_mask",
        "check_answer_pool_inputs",
        "AnswerBiGRUAttention",
        "reference_token_mask",
        "AnswerBiGRUCoAttentionMeanPool",
        "ScalarMix",
        "gwet_ac2",
        "metrics",
        "optimizer_groups",
        "read_data",
        "read_rubric",
        "make_split",
        "device_name",
        "release",
        "tokenizer",
        "encoder",
        "preflight",
        "prepare_features",
        "SingleScoreModel",
        "Engine",
        "ordinal_copy",
        "seed_everything",
        "make_model",
        "fit",
        "run_training",
        "prepare_roberta_rubric",
        "table_rows",
    }
    definitions = []
    for node in source.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name not in keep:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        text = ast.unparse(node)
        if (
            text.startswith("TOLERANCE_REFERENCE =")
            or text.startswith("base_metrics =")
            or text.startswith("MAIN_METRICS =")
        ):
            continue
        if text.startswith("EXPERIMENT ="):
            text = "EXPERIMENT = " + repr(
                "ST3_Dual_Rubrik_S1S2S3" + ("_Sigmoid" if sigmoid else "")
            )
        if text.startswith("CODE_SHA256 ="):
            text = "CODE_SHA256 = '__CODE_SHA256__'"
        if text.startswith("DATA_COMMIT ="):
            text = "DATA_COMMIT = 'c52626e674486bf8503bd6486774cd79a6dffd5c'"
        if text.startswith("INPUTS ="):
            values = ast.literal_eval(node.value)
            values["dataset"]["path"] = "skripsi_final/input/Dataset_AES.xlsx"
            values["rubric"]["path"] = "skripsi_final/input/Rubrik_AES.xlsx"
            text = "INPUTS = " + repr(values)
        if text.startswith("CFG ="):
            values = ast.literal_eval(node.value)
            values.pop("tolerance_points", None)
            values.pop("tolerance_basis", None)
            values.update(
                recipe="ST3_dual_rubric_concat",
                refit_horizon="maximum_cv_epochs",
                rubric_roberta_policy="S1_frozen_S3_online_shared_encoder",
            )
            if sigmoid:
                values.update(recipe="ST3_dual_rubric_concat_sigmoid", output_activation="sigmoid")
            text = "CFG = " + repr(values)
        if getattr(node, "name", "") == "SingleScoreModel":
            init = next(n for n in node.body if getattr(n, "name", "") == "__init__")
            init.body += ast.parse("""
if self.scenario == 'S3':
    # Vektor rubrik BGE dan RoBERTa baru digabung setelah keduanya terbentuk.
    self.register_buffer('rubric_roberta_ids', torch.tensor(cfg['rubric_roberta_ids'], dtype=torch.long))
    self.register_buffer('rubric_roberta_mask', torch.tensor(cfg['rubric_roberta_mask'], dtype=torch.long))
    with torch.random.fork_rng(devices=[]):
        old = self.rubric_query
        self.rubric_query = nn.Linear(1792, width, bias=False)
        with torch.no_grad():
            self.rubric_query.weight[:, :1024].copy_(old.weight)
            self.rubric_query.weight[:, 1024:].zero_()
""").body
            node.body += ast.parse("""
def encode_roberta_rubric(self):
    # Encoder yang sama, bobot terkini; tidak detach selama training.
    encoded = self.roberta(input_ids=self.rubric_roberta_ids,
                          attention_mask=self.rubric_roberta_mask, return_dict=True)
    return torch.nn.functional.normalize(encoded.last_hidden_state[:, 0].float().mean(0, keepdim=True), dim=1)
""").body
            text = ast.unparse(node)
            text = text.replace(
                "q = self.rubric_query(self.rubric_vector.float())",
                "rubric = self.rubric_vector.float()\n                if self.scenario == 'S3':\n                    rubric = torch.cat([rubric, self.encode_roberta_rubric()], dim=1)\n                q = self.rubric_query(rubric)",
            )
            if sigmoid:
                text = text.replace(
                    "prediction = self.head(features)", "prediction = self.head(features).sigmoid()"
                )
        if getattr(node, "name", "") == "fit":
            # Keep ST2 fit math and use ST3's horizon for both CV and refit.
            text = text.replace(
                "total_steps = batches * epochs", "total_steps = batches * cfg['epochs']"
            )
            text = text.replace(
                "'schedule_horizon_epochs': epochs", "'schedule_horizon_epochs': cfg['epochs']"
            )
            tree = ast.parse(text)

            class Quiet(ast.NodeTransformer):
                def visit_Expr(self, n):
                    if isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "print":
                        return None
                    if (
                        isinstance(n.value, ast.Call)
                        and getattr(n.value.func, "attr", "") == "set_postfix"
                    ):
                        return None
                    return n

            tree = Quiet().visit(tree)
            ast.fix_missing_locations(tree)
            text = ast.unparse(tree).replace(
                "history.append(row)",
                "log_epoch(scenario, stage, epoch, epochs, row, best_epoch, wait, cfg)\n        history.append(row)",
            )
        if getattr(node, "name", "") == "run_training":
            text = text.replace(
                "'refit_epochs': refit_epochs,",
                "'refit_epochs': refit_epochs, 'scheduler_horizon_epochs': cfg['epochs'],",
            )
        definitions.append(formatted(text))
    definitions += [formatted(ast.unparse(n)) for n in extra.body if isinstance(n, ast.FunctionDef)]
    # Reuse the already checked portable tensor packaging, embedded as visible functions.
    packaging = ast.parse((ROOT / "scripts/dual_three.py").read_text())
    for node in packaging.body:
        if getattr(node, "name", "") == "download_final_result":
            continue  # Optional widget UI is defined in the visible local sections.
        if getattr(node, "name", "") in ["package_final_results", "download_final_result"] or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", "") == "RECONSTRUCT_AES_Dual_Rubrik" for t in node.targets)
        ):
            definitions.append(formatted(ast.unparse(node)))
    definitions.insert(0, "from IPython.display import display\n")
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        cells.append(
            {
                "cell_type": "code",
                "metadata": {},
                "source": formatted(text).rstrip().splitlines(True),
                "execution_count": None,
                "outputs": [],
            }
        )

    md("""# AES ST3 — S1 / S2 / S3 — Dual Rubrik

| Skenario | Model dan jalur |
|---|---|
| S1 | RoBERTa fine-tuned + ScalarMix/BiGRU/co-attention; rubrik RoBERTa pretrained frozen seperti ST2 |
| S2 | BGE-M3 frozen → proyeksi256; rubrik BGE frozen mengondisikan fitur |
| S3 | RoBERTa768 dan BGE1024→256 terpisah → concat1024 → MLP256 → satu subtotal |

**Khusus S3:** rubrik guru yang sama → BGE1024 frozen dan RoBERTa768 online → **concat1792→query128** → perhatian token jawaban dan residual. Dua representasi, bukan dua rubrik penilaian baru. Encoder RoBERTa esai/rubrik berbagi bobot yang dilatih; fitur BGE frozen dicache.

Semua skenario fresh **5CV → refit → satu TEST**. Maks25epoch/patience5; refit ceil median best epoch masing-masing, horizon scheduler tetap25 sesuai ST3. Perubahan rubrik membutuhkan CV baru; hasil CV ST2 tidak dipakai memilih epoch varian ini. Total18fit, tanpa HPO baru. S1/S2 memakai resep ST2, bukan Trial60 multi-trait.

**Target satu Skor_Total per jawaban (0–10)**, bukan empat keluaran trait. Empat metrik: RMSE dari skor dibagi10, Pearson, QWK, Gwet AC2. Koefisien tiga terakhir tetap asli, bisa negatif/undefined. Head linear lama tidak dibatasi sigmoid; prediksi di luar0–10 tetap tercatat dan RMSE secara teori bisa >1. Tidak memotong prediksi untuk memperbagus RMSE. TRAIN online, TRAIN final in-sample, OOF, TEST dibedakan.

Dua file otomatis GitHub pada folder `skripsi_final/input`. Dataset sumber2690 termasuk2nol tetap utuh; validasi kode menghasilkan2688aktif. Rubrik sumber memuat deskriptor0, tidak diubah. Guru hanya target loss/evaluasi. Pilih GPU dari menu Colab, lalu Run all pada runtime baru.
""")
    if sigmoid:
        intro = "".join(cells[0]["source"]).replace("— Dual Rubrik", "— Dual Rubrik + Sigmoid")
        intro = intro.replace(
            "Head linear lama tidak dibatasi sigmoid; prediksi di luar0–10 tetap tercatat dan RMSE secara teori bisa >1. Tidak memotong prediksi untuk memperbagus RMSE.",
            "**Ketiga skenario memakai sigmoid setelah MLP**: output0–1 kemudian dikembalikan ke subtotal0–10. Ini aktivasi saat training dan prediksi, bukan clipping laporan. Bobot/query/residual awal, resep dan split lainnya tetap; tidak ada janji QWK meningkat. Gunakan folder baru dan training ulang, jangan pakai hasil versi linear.",
        )
        cells[0]["source"] = intro.splitlines(True)
    md("## 1. Setup pustaka")
    # Widgets are optional download controls, not a training dependency.
    code(SETUP)
    md(
        "## 2. Konfigurasi dan fungsi bersama\nSetiap cell mendefinisikan satu fungsi atau model. Training baru dipanggil di section S1/S2/S3."
    )
    for text in definitions:
        name = next(
            (
                getattr(n, "name", "")
                for n in ast.parse(text).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            ),
            "",
        )
        code(("# " + name.replace("_", " ") + "\n" if name else "") + text)
    md("## 3. Input GitHub dan validasi label")
    code("""ROOT = (Path('/content') if Path('/content').is_dir() else Path.cwd())/EXPERIMENT
ROOT.mkdir(parents=True, exist_ok=True)
paths = download_inputs(ROOT)
bundle = read_data(paths['dataset'])
rubric_records, rubric_text = read_rubric(paths['rubric'])
split = make_split(bundle, CFG)
if split['split_sha256'] != '180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc':
    raise ValueError('Split tidak cocok dengan acuan ST3.')
print('Sumber:', bundle.summary['before'], '| Aktif:', len(bundle.rows), '| Pending:', len(bundle.summary['excluded']))
print('Development:', len(split['development']), '| TEST:', len(split['test']))
""")
    md(
        "## 4. Tokenisasi dan vektor frozen\nSoal+kunci menjadi konteks, lalu jawaban siswa. Seluruh jawaban dicakup oleh window; preflight menolak konteks terpotong."
    )
    code("""tokens = {role: tokenizer(CFG, role) for role in ['roberta','bge']}
coverage = preflight(bundle, CFG, tokens)
bge, rubric_bge, bge_coverage = prepare_features(bundle, rubric_text, CFG, ROOT, tokens['bge'])
rubric_roberta = prepare_roberta_rubric(rubric_text, CFG, ROOT, tokens['roberta'])
# Token rubrik online disimpan sekali, vektornya dihitung ulang dengan bobot S3 terkini.
rubric_windows, rubric_info = content_windows(rubric_text, tokens['roberta'], CFG['roberta_max_length'], CFG['roberta_overlap'])
rubric_tokens = tokens['roberta'].pad(rubric_windows, return_tensors='pt')
CFG.update(rubric_roberta_ids=rubric_tokens['input_ids'].tolist(),
           rubric_roberta_mask=rubric_tokens['attention_mask'].tolist())
reports = {}
run_dirs = {}
archives = {}
""")
    for scenario in ["S1", "S2", "S3"]:
        md(
            f'## {5+len([s for s in ["S1","S2","S3"] if s<scenario])}. {scenario} — CV, refit, TEST\nModel baru; hasil selesai dapat dipakai ulang jika kontrak identik. Fit terputus diulang.'
        )
        code(f"""cfg_{scenario} = {{**CFG, 'scenario': '{scenario}'}}
run_dirs['{scenario}'] = ROOT/('{scenario}_'+identity({{'cfg': cfg_{scenario}, 'code': CODE_SHA256}})[:16])
reports['{scenario}'] = run_training(bundle, bge, {'rubric_roberta' if scenario=='S1' else 'rubric_bge'}, cfg_{scenario}, tokens['roberta'], split, run_dirs['{scenario}'])
print_cv_summary(reports['{scenario}'])
print_stage_summary('{scenario}', 'TRAIN FINAL (in-sample)', reports['{scenario}']['train_refit']['metrics'], cfg_{scenario})
""")
        md(f"### {scenario} — Laporan\nTidak melakukan training atau TEST ulang.")
        code(
            f"archives['{scenario}'] = export_scenario(reports['{scenario}'], bundle, split, cfg_{scenario}, run_dirs['{scenario}'])"
        )
    md(
        "## 8. Perbandingan dan unduhan\nLaporan ZIP mandiri; bobot tensor terpisah≤30MB. Satu file otomatis, sisanya pilih tombol satu per satu. Simpan sebelum runtime berakhir. Semua hasil siswa tetap privat."
    )
    code("""comparison = export_comparison(reports, ROOT)
download_paths = []
for scenario, archive in archives.items():
    download_paths.extend(package_final_results(archive, scenario=scenario))
download_paths.append(comparison)
download_final_result(download_paths)
""")
    md("## 9. Prediksi jawaban baru (opsional)")
    code("""SOAL = ''
KUNCI_JAWABAN = ''
JAWABAN_SISWA = ''
if all(t.strip() for t in [SOAL,KUNCI_JAWABAN,JAWABAN_SISWA]):
    display(pd.DataFrame([predict_new(SOAL,KUNCI_JAWABAN,JAWABAN_SISWA,
        reports[s]['cfg'],run_dirs[s],tokens['roberta']) for s in SCENARIOS]))
else:
    print('Opsional: isi tiga teks, lalu ulang hanya cell ini.')
""")
    md("""## Referensi dan batas klaim
RoBERTa: Liu dkk.(2019), arXiv:1907.11692. BGE-M3: Chen dkk.(2024), arXiv:2402.03216. ScalarMix: Peters dkk.(2018), ELMo, NAACL. Co-attention AES: Zhang & Litman(2018), “Co-Attention Based Neural Network for Source-Dependent Essay Scoring”, BEA. AdamW: Loshchilov & Hutter(2019), ICLR. QWK: Cohen(1968); Gwet AC2: Gwet(2014).

Concat rubrik1792→128 dan inisialisasi blok RoBERTa nol merupakan adaptasi lokal; manfaat belum diuji. S1/S2 baseline mengikuti ST2; S3 treatment baru. Ini perbandingan konfigurasi sistem, bukan isolasi seluruh efek encoder/fusion. Holdout telah berulang dilihat sehingga TEST baru tetap eksploratif. Kode lolos uji teknis sintetis; bukan bukti hasil pretrained GPU.
""")
    cells = st3_process_layout(cells)
    canonical = "\n\n".join(
        "".join(c["source"]).rstrip() for c in cells if c["cell_type"] == "code"
    )
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for number, cell in enumerate(cells):
        cell["id"] = f"st3dual-{number:03d}"
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"name": notebook_name},
            "accelerator": "GPU",
            "aes": {
                "code_sha256": fingerprint,
                "parent": "6d6127197b991c071261d7749a0ea469877af50d" if sigmoid else PARENT,
                "scenarios": ["S1", "S2", "S3"],
                "variant": "ST3_single_score_dual_rubric_concat" + ("_sigmoid" if sigmoid else ""),
                "cv_fits": 15,
                "refit_fits": 3,
                "rubric_extra_parameters": 98304,
                "rubric_fusion": "1024+768->1792->128",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = ROOT / "skripsi_final/notebook" / notebook_name
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    runtime = "\n\n".join(definitions).replace("__CODE_SHA256__", fingerprint)
    runtime_name = "st3_dual_three_sigmoid.py" if sigmoid else "st3_dual_three.py"
    (ROOT / "scripts" / runtime_name).write_text(runtime)
    print("Built", len(cells), "cells;", fingerprint)


if __name__ == "__main__":
    build(sigmoid="--sigmoid" in __import__("sys").argv)
