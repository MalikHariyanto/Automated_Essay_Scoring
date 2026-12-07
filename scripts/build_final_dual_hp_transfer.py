"""Build the same multi-trait notebook, transferring S1/S2 training settings to S3."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

import black

ROOT = Path(__file__).resolve().parents[1]
PARENT = "0dbf35a693c23346a628a31a1ab80693dc192066"
NAME = "AES_Final_Dual_Rubrik_S1S2S3_HP_Transfer.ipynb"
RUNTIME = "scripts/final_dual_hp_transfer.py"

TRANSFER = """
if scenario == "S3":
    # LR encoder mengikuti S1; LR modul dan pengaturan training mengikuti S2.
    s1 = configure_scenario(shared, "S1")
    s2 = configure_scenario(shared, "S2")
    cfg.update(
        candidate="S3_dual_rubric_hp_transfer",
        parent_recipe="E48_dual_rubric_concat_with_S1S2_training_parameters",
        encoder_lr=s1["encoder_lr"],
        s3_encoder_lr=s1["encoder_lr"],
        head_lr=s2["head_lr"],
        projection_lr=s2["head_lr"],
        s3_mlp_lr=s2["head_lr"],
        s3_layers_lr=s2["head_lr"],
        rubric_lr=s2["rubric_lr"],
        total_head_lr=s2["head_lr"],
        weight_decay=s2["weight_decay"],
        warmup_ratio=s2["warmup_ratio"],
        s3_mlp_dropout=s2["simple_dropout"],
        total_loss_weight=s2["total_loss_weight"],
        organization_loss_ratio=s2["organization_loss_ratio"],
        training_parameter_source="S1_encoder_S2_modules_Trial60_transfer_no_new_HPO",
    )
"""


def load(path):
    return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=ROOT).decode()


class TransferSettings(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = node.value.replace(
                "AES_Final_Rubrik_Per_Skenario", "AES_Final_Dual_HP_Transfer"
            ).replace("AES_Final_Rubrik_Backup.zip", "AES_Final_Dual_HP_Transfer_Backup.zip")
        return node

    def visit_FunctionDef(self, node):
        if node.name == "configure_scenario":
            assert isinstance(node.body[-1], ast.Return)
            node.body[-1:-1] = ast.parse(TRANSFER).body
        if node.name == "scenario_settings_table":
            # Record the additional transferred rates and loss weight in the existing Excel sheet.
            for item in ast.walk(node):
                if isinstance(item, ast.Dict) and any(
                    isinstance(k, ast.Constant) and k.value == "LR head" for k in item.keys
                ):
                    extra = ast.parse(
                        """{
                        "LR projection S3": cfg["projection_lr"] if scenario == "S3" else None,
                        "LR ScalarMix/norm S3": cfg["s3_layers_lr"] if scenario == "S3" else None,
                        "LR head subtotal S3": cfg["total_head_lr"] if scenario == "S3" else None,
                        "Rasio loss Organisasi": cfg["organization_loss_ratio"],
                        "Dropout rubric attention S3": 0.1 if scenario == "S3" else None,
                        }""",
                        mode="eval",
                    ).body
                    item.keys.extend(extra.keys)
                    item.values.extend(extra.values)
        return self.generic_visit(node)


def rewrite(text, old_sha):
    tree = TransferSettings().visit(ast.parse(text.replace(old_sha, "__CODE_SHA256__")))
    ast.fix_missing_locations(tree)
    return black.format_str(ast.unparse(tree), mode=black.Mode(line_length=100)).rstrip()


def build():
    notebook = json.loads(load("skripsi_final/notebook/AES_Final_Dual_Rubrik_S1S2S3.ipynb"))
    old_sha = notebook["metadata"]["aes_final"]["code_sha256"]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = rewrite("".join(cell["source"]), old_sha)
            # Show the actual scenario settings before any training starts.
            if "SHARED_CONFIG = dict(cfg)" in source:
                source += "\n\ndisplay(scenario_settings_table(SHARED_CONFIG))"
            cell.update(source=source.splitlines(True), outputs=[], execution_count=None)
    notebook["cells"][0]["source"] = (
        """# AES Final Dual Rubrik — S1 / S2 / S3 — Transfer Hyperparameter

| Skenario | Esai dan rubrik | Model di kode |
|---|---|---|
| S1 | RoBERTa fine-tuned, jalur sendiri | RubricSingleEncoderJoint |
| S2 | BGE-M3 frozen, jalur sendiri | RubricSingleEncoderJoint |
| S3 | Kedua encoder terpisah, lalu concat | FusionJoint |

**Perubahan: pengaturan training S1/S2 diterapkan ke S3.** ScalarMix, projection256,
LayerNorm, concat, perhatian rubrik/prompt/antartrait, head kategori, subtotal dan EMA
tetap. S1/S2 mempertahankan resep sebelumnya. Ini transfer konfigurasi, tanpa HPO baru.

| Pengaturan S3 | Sebelumnya | Varian ini |
|---|---:|---:|
| LR RoBERTa | 5e-6 | 1.640743321580258e-5 |
| LR projection, head, ScalarMix/norm, subtotal | 1e-4 | 3.345252006826264e-5 |
| LR modul rubrik | 3e-5 | 3.345252006826264e-5 |
| Weight decay | 0.01 | 0.03 |
| Warmup ratio | 0.10 | 0.10 |
| Dropout head trait/subtotal | 0.20 | 0.30 |
| Bobot loss subtotal | 0.50 | 0.25 |
| Rasio loss Organisasi 1:2 | 1.20:1 | 1:1 |

Dropout rubric attention tetap0.10, dropout bawaan encoder tetap. Dimensi/model tidak
diubah. ScalarMix tetap4layer + gamma; LR-nya mengikuti kelompok modul non-encoder.
Epoch maksimum25, patience5, batch efektif8/micro1, seed44 dan split tetap.

**Cara run:** pilih GPU, jalankan14 section berurutan. Dataset dan rubrik otomatis dari
GitHub. Sumber2690 tetap termasuk dua label nol; validasi kode memisahkan dua record
sehingga2688 aktif. Semua skenario fresh5CV→refit→TEST, total15fold+3refit.
Folder hasil baru `/content/AES_Final_Dual_HP_Transfer`; hasil lama tidak ditimpa.

Target: empat trait + head subtotal per jawaban. Empat metrik utama: RMSE, Pearson,
QWK, Gwet AC2; ringkasan utama mean empat trait, bukan total siswa. RMSE dari skor
skala0–1 sesuai rentang aktif rubrik; koefisien agreement/korelasi tetap asli.
Hasil GPU varian ini belum tersedia; peningkatan tidak dijamin.
""".splitlines(True)
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        text = text.replace(
            "S1/S2: nilai training transfer Trial60 + modul rubrik baru, bukan baseline E47 identik. S3: resep E48 dual rubrik. Tidak ada HPO baru.",
            "S1/S2 tetap resep dual rubrik sebelumnya. S3 memakai pengaturan training S1/S2; arsitektur dual rubrik tetap. Tabel konfigurasi aktual ditampilkan sebelum training. Tidak ada HPO baru.",
        )
        if text.startswith("## 01"):
            text += "\nNilai BASE_CONFIG adalah nilai dasar resep lama; konfigurasi aktual tiap skenario ditetapkan dan ditampilkan pada section09.\n"
        cell["source"] = text.splitlines(True)
    canonical = "\n\n".join(
        "".join(c["source"]).rstrip() for c in notebook["cells"] if c["cell_type"] == "code"
    )
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for i, cell in enumerate(notebook["cells"]):
        cell["id"] = f"dual-hp-transfer-{i:03d}"
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    notebook["metadata"]["colab"]["name"] = NAME
    notebook["metadata"]["aes_final"].update(
        code_sha256=fingerprint,
        parent=PARENT,
        variant="dual_rubric_S1S2_training_parameters_to_S3",
        training_parameter_source="S1_encoder_S2_modules_Trial60_transfer_no_new_HPO",
    )
    (ROOT / "skripsi_final/notebook" / NAME).write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    )
    runtime = rewrite(load("scripts/final_rubric_scenarios.py"), old_sha)
    (ROOT / RUNTIME).write_text(runtime.replace("__CODE_SHA256__", fingerprint) + "\n")
    print("Built14 process cells:", NAME, "codeSHA", fingerprint)


if __name__ == "__main__":
    build()
