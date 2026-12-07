"""Build the dual-rubric HP-transfer recipe with explicit, simple learning rates."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "b8df3b978f15bd7ad7b7e47ec007f9143a95ad46"
NAME = "AES_Final_Dual_Rubrik_S1S2S3_Standard_LR.ipynb"
GROUPS = '''def joint_optimizer_groups(model, cfg):
    if cfg["scenario"] == "S3":
        return e48_optimizer_groups(model, cfg)
    groups = {
        "roberta": {"name": "roberta", "lr": cfg["encoder_lr"], "params": []},
        "rubric": {"name": "rubric", "lr": cfg["rubric_lr"], "params": []},
        "head": {"name": "head", "lr": cfg["head_lr"], "params": []},
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = "head"
        if name.startswith("roberta."):
            group = "roberta"
        elif name.startswith("rubric_"):
            group = "rubric"
        groups[group]["params"].append(parameter)
    result = [group for group in groups.values() if group["params"]]
    members = [id(p) for group in result for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(members) != len(set(members)) or set(members) != expected:
        raise ValueError("Cakupan optimizer tidak lengkap atau duplikat.")
    return result
'''


def read(path):
    return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=ROOT).decode()


def rewrite(source, old_sha):
    source = source.replace(old_sha, "__CODE_SHA256__")
    source = source.replace("AES_Final_Dual_HP_Transfer", "AES_Final_Dual_Standard_LR")
    source = source.replace("rubric_lr=3.345252006826264e-05", "rubric_lr=3e-05")
    source = source.replace("1.640743321580258e-05", "5e-06")
    source = source.replace("3.345252006826264e-05", "0.0001")
    source = source.replace("S3_dual_rubric_hp_transfer", "S3_dual_rubric_standard_lr")
    source = source.replace("_rubric_fresh", "_rubric_standard_lr")
    source = source.replace(
        "S1_encoder_S2_modules_Trial60_transfer_no_new_HPO",
        "fixed_encoder_5e-6_heads_1e-4_rubric_3e-5_no_new_HPO",
    )
    lines = source.splitlines(True)
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "joint_optimizer_groups":
            lines[node.lineno - 1:node.end_lineno] = GROUPS.splitlines(True)
            break
    return "".join(lines)


def build():
    notebook = json.loads(read(
        "skripsi_final/notebook/AES_Final_Dual_Rubrik_S1S2S3_HP_Transfer.ipynb"
    ))
    old_sha = notebook["metadata"]["aes_final"]["code_sha256"]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell.update(source=rewrite("".join(cell["source"]), old_sha).splitlines(True),
                        outputs=[], execution_count=None)
    notebook["cells"][0]["source"] = '''# AES Final Dual Rubrik — S1 / S2 / S3 — LR Sederhana

| Komponen trainable | S1 | S2 | S3 |
|---|---:|---:|---:|
| Encoder RoBERTa | 5e-6 | Tidak digunakan | 5e-6 |
| Encoder BGE-M3 | Tidak digunakan | Frozen | Frozen |
| Head, projection, ScalarMix/norm | 1e-4 | 1e-4 | 1e-4 |
| Modul penghubung rubrik | 3e-5 | 3e-5 | 3e-5 |

Berangkat dari versi HP Transfer. LR encoder, head, dan modul rubrik ditetapkan
sebelum run. Kelompok optimizer S1/S2 sekarang memisahkan modul rubrik agar LR
rubrik3e-5 benar-benar dipakai. Parameter shared RoBERTa untuk esai dan rubrik
mengikuti LR encoder5e-6. BGE frozen tetap tidak menerima update optimizer.

Rubrik tiap trait tetap melalui jalur encoder masing-masing dan berinteraksi dengan
representasi jawaban seperti versi induk. Weight decay0.03, dropout head0.30,
warmup0.10, bobot subtotal0.25, rasio loss Organisasi1:1, EMA, split, sampler,
max25epoch/patience5/batch8micro1 dan aturan pemilihan model tetap versi induk.
LR tersebut adalah konfigurasi tetap yang dipilih pengguna, tanpa HPO baru.

Jalankan14 cell proses berurutan pada runtime GPU baru. Semua skenario5CV→refit→TEST.
Konfigurasi aktual tampil sebelum training dan tersimpan dalam laporan.
Folder hasil `/content/AES_Final_Dual_Standard_LR`; identitas kode/config terpisah.
Hasil pretrained GPU varian ini belum tersedia.
'''.splitlines(True)
    for cell in notebook["cells"][1:]:
        if cell["cell_type"] == "markdown":
            text = "".join(cell["source"])
            if text.startswith("## 09"):
                text = """## 09 · Siapkan konfigurasi dan tempat hasil tiga skenario

LR RoBERTa S1/S3 adalah 5e-6, head/projection/norm 1e-4, dan modul rubrik
3e-5. BGE pada S2/S3 frozen. Pengaturan non-LR mengikuti versi HP Transfer.
Tabel konfigurasi aktual ditampilkan sebelum training.
"""
            if text.startswith("## Referensi metode"):
                text += "\nVarian LR sederhana menetapkan LR sebelum run. Asal historis Trial60 pada catatan di atas menjelaskan versi induk; angka LR aktual varian ini tercantum pada tabel konfigurasi.\n"
            cell["source"] = text.splitlines(True)
    canonical = "\n\n".join("".join(c["source"]).rstrip() for c in notebook["cells"] if c["cell_type"] == "code")
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"dual-standard-lr-{index:03d}"
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    notebook["metadata"]["colab"]["name"] = NAME
    notebook["metadata"]["aes_final"].update(code_sha256=fingerprint, parent=PARENT,
        variant="dual_rubric_standard_lr", training_parameter_source="fixed_simple_lr_no_new_HPO")
    (ROOT / "skripsi_final/notebook" / NAME).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    runtime = rewrite(read("scripts/final_dual_hp_transfer.py"), old_sha)
    (ROOT / "scripts/final_dual_standard_lr.py").write_text(runtime.replace("__CODE_SHA256__", fingerprint))
    print(NAME, fingerprint)


if __name__ == "__main__":
    build()
