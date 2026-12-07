"""Build a native S1/S2/S3 notebook with rubric and essay in the same encoder input."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "5d28925d37778c7f2c771de682b552595775ea64"
NAME = "AES_Final_Rubrik_Input_Gabungan_S1S2S3.ipynb"
DEFINITIONS = ROOT / "scripts/combined_rubric_input_sections.py"
REMOVED = {
    "RubricSingleEncoderJoint",
    "rubric_bge_features",
    "save_rubric_representations",
    "context_token_ids",
    "reference_context_positions",
}
RUBRIC_READERS = {"split_rubric_sections", "read_rubric_descriptors", "rubric_excel_descriptors"}


def read(path):
    return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=ROOT).decode()


def replace_nodes(source, replacements, removed):
    lines = source.splitlines(True)
    nodes = ast.parse(source).body
    for node in reversed(nodes):
        name = getattr(node, "name", "")
        if name in removed:
            lines[node.lineno - 1 : node.end_lineno] = []
        elif name in replacements:
            lines[node.lineno - 1 : node.end_lineno] = (replacements[name] + "\n").splitlines(True)
    return "".join(lines)


def build():
    additions_source = DEFINITIONS.read_text()
    additions = {
        node.name: ast.get_source_segment(additions_source, node)
        for node in ast.parse(additions_source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    original = read("scripts/final_dual_standard_lr.py")
    notebook = json.loads(
        read("skripsi_final/notebook/AES_Final_Dual_Rubrik_S1S2S3_Standard_LR.ipynb")
    )
    old_sha = notebook["metadata"]["aes_final"]["code_sha256"]
    source_nodes = {
        node.name: ast.get_source_segment(original, node)
        for node in ast.parse(original).body
        if hasattr(node, "name")
    }
    # The new audit function replaces the old standalone-rubric vector export.
    replacements = {k: v for k, v in additions.items() if k != "save_joint_input_audit"}
    replacements["save_rubric_representations"] = additions["save_joint_input_audit"]

    def rewrite(source):
        source = replace_nodes(source, replacements, REMOVED - {"save_rubric_representations"})
        source = source.replace(old_sha, "__CODE_SHA256__")
        lines = source.splitlines(True)
        for node in reversed(ast.parse(source).body):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "BASE_CONFIG"
                and node.value.func.attr == "update"
            ):
                lines[node.lineno - 1 : node.end_lineno] = [
                    'BASE_CONFIG.update(input_policy="joint_four_fields_sliding_v1", input_format="single_sequence")\n'
                ]
        source = "".join(lines)
        obsolete = {
            "context_max_tokens",
            "question_max_tokens",
            "rubric_attention",
            "rubric_query_dim",
            "rubric_heads",
            "rubric_dropout",
            "rubric_lr",
        }
        source = "".join(
            line
            for line in source.splitlines(True)
            if not any(line.startswith('    "' + key + '":') for key in obsolete)
        )
        source = source.replace("AES_Final_Dual_Standard_LR", "AES_Final_Rubrik_Input_Gabungan")
        source = source.replace(
            "save_rubric_representations(cfg, rubric, output, folder)",
            "save_joint_input_audit(cfg, output, folder)",
        )
        source = source.replace(
            '"policy": "three_inputs_mean_CLS_then_L2_v2",',
            '"policy": "joint_four_fields_sliding_v1",\n        "rubric_texts": cfg["rubric_texts"],\n        "rubric_sha256": cfg["rubric_descriptors_sha256"],',
        )
        source = source.replace(
            '"feature_source": "Pertanyaan + Kunci_Jawaban + Jawaban",',
            '"feature_source": "Pertanyaan + Kunci_Jawaban + Rubrik + Jawaban",',
        )
        source = source.replace(
            'f"{role}: tiga input ', 'f"{role}: input soal/kunci/rubrik/jawaban '
        )
        source = source.replace("            rubric=rubric.numpy(),\n", "")
        source = source.replace('        "context_max_tokens": cfg["context_max_tokens"],\n', "")
        source = source.replace('        "question_max_tokens": cfg["question_max_tokens"],\n', "")
        source = source.replace(
            '("answer_positions", "reference_positions", "segments")',
            '("answer_positions", "reference_positions", "segments", "all_content_positions", "question_positions")',
        )
        source = source.replace(
            '"answer_tokens_uncovered": sum((s["answer_tokens_uncovered"] for s in coverage)),',
            '"answer_tokens_uncovered": sum((s["answer_tokens_uncovered"] for s in coverage)),\n            "rubric_tokens_uncovered": sum((s["rubric_tokens_uncovered"] for s in coverage)),\n            "all_tokens_uncovered": sum((s["all_tokens_uncovered"] for s in coverage)),',
        )
        source = source.replace(
            '"Dropout rubric attention S3": 0.1 if scenario == "S3" else None,',
            '"Jalur rubrik": "Teks dalam input encoder",',
        )
        source = source.replace('"LR modul rubrik": cfg["rubric_lr"],', "")
        source = source.replace(
            '"Parameter tambahan": cfg["new_parameters"],',
            "",
        )
        source = source.replace('"Encoder rubrik:"', '"Encoder input gabungan:"')
        source = source.replace('"Encoder rubrik"', '"Encoder input"')
        source = source.replace('"Encoder rubrik dilatih"', '"Encoder yang dilatih"')
        return "\n".join(line.rstrip() for line in source.split("\n"))

    runtime = rewrite(original)
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    readers = "\n\n".join(
        source_nodes[k]
        for k in ["split_rubric_sections", "read_rubric_descriptors", "rubric_excel_descriptors"]
    )
    rubric_setup = """rubric_texts = rubric_excel_descriptors(input_paths["rubric"].read_bytes())
rubric_texts, rubric_hash = read_rubric_descriptors(
    None, "Rubrik guru; SHA256:" + digest(input_paths["rubric"]), rubric_texts
)
cfg.update(rubric_texts=rubric_texts, rubric_descriptors_sha256=rubric_hash,
           input_policy="joint_four_fields_sliding_v1", input_format="single_sequence",
           rubric_input="combined_text")
"""
    for index, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        if index == 4:
            # Rubric readers move before tokenization so the preflight uses all fields.
            nodes = ast.parse(source).body
            source = "\n\n".join(
                ast.get_source_segment(source, n)
                for n in nodes
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            )
            source = replace_nodes(source, {}, RUBRIC_READERS)
            source += '\n\nbge = None\nrubric_vectors = None\nprint("Fitur BGE disiapkan saat skenario S2/S3 dijalankan.")\n'
        source = rewrite(source)
        if index == 1:
            source += "\n\n" + readers + "\n\n" + rubric_setup
        if index in (10, 11):
            scenario = "S2" if index == 10 else "S3"
            target = f'print("Encoder input gabungan:", cfg_{scenario}["rubric_encoder"])'
            assert target in source
            source = source.replace(
                target, target + f"\nbge = bge_features(bundle, cfg_{scenario}, ROOT)"
            )
        source = source.replace('"Encoder rubrik:"', '"Encoder input gabungan:"')
        source = source.replace('"Encoder rubrik"', '"Encoder input"')
        source = source.replace('"Encoder rubrik dilatih"', '"Encoder yang dilatih"')
        cell.update(source=source.splitlines(True), outputs=[], execution_count=None)

    notebook["cells"][0]["source"] = (
        """# AES Final — Rubrik dalam Input — S1 / S2 / S3

Urutan teks setiap jawaban adalah **soal → kunci jawaban → empat rubrik → jawaban siswa**.
S1 memakai tokenizer dan RoBERTa sendiri. S2 memakai tokenizer dan BGE-M3 frozen.
S3 memakai kedua jalur encoder tersebut, lalu menggabungkan fitur RoBERTa (768)
dan hasil proyeksi BGE (256).
S1 dijalankan sebelum ekstraksi fitur BGE untuk S2/S3.

Teks gabungan yang panjang dibagi ke window. Batas token dan overlap tetap mengikuti
versi LR sederhana. Semua token soal/kunci/rubrik/jawaban dicakup. Window tanpa token
soal memakai CLS sebagai query konteks pada cabang prompt attention S3. Attention
pooling S3 membaca konten gabungan setiap window. Mean antarwindow tetap.
Budget konteks khusus versi input lama tidak diterapkan pada urutan gabungan penuh.

Rubrik diproses bersama jawaban pada encoder. Modul encoding/attention khusus rubrik
terpisah digantikan oleh input gabungan. Head per trait S3, ScalarMix, projection,
prompt/intertrait attention, subtotal dan model dasar S1/S2 dipertahankan.

LR RoBERTa S1/S3 **5e-6**; head/projection/ScalarMix/norm **1e-4**. BGE frozen.
Parameter modul rubrik terpisah sudah tidak ada; seluruh teks rubrik S1/S3 mendapat
pengaruh training melalui encoder RoBERTa bersama. Hyperparameter non-LR tetap versi
induk LR sederhana: weight decay 0.03, dropout head 0.30, warmup 0.10,
bobot loss subtotal 0.25 dan rasio loss Organisasi 1:1. EMA tetap digunakan.
Training maksimal 25 epoch, patience 5, batch efektif 8, microbatch 1 dan seed 44.

Jalankan 14 cell proses secara berurutan pada runtime GPU baru. Kode fungsi terlihat
langsung di cell sesuai prosesnya. Dataset dan rubrik diambil dari GitHub dengan hash
terkunci. Data sumber berisi 2690 baris termasuk dua baris bernilai nol; 2688 baris
dipakai dalam analisis. Setiap skenario menjalankan 5-fold CV → refit → TEST.
Folder hasil baru `/content/AES_Final_Rubrik_Input_Gabungan`. Hasil GPU belum tersedia.
""".splitlines(
            True
        )
    )
    for cell in notebook["cells"][1:]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        if text.startswith("## 04"):
            text = "## 04 · Tokenisasi dan window input gabungan\n\nPeriksa contoh token dari soal, kunci, rubrik dan jawaban.\n"
        if text.startswith("## 05"):
            text = "## 05 · Fungsi ekstraksi fitur encoder\n\nBGE frozen dijalankan pada section skenario S2/S3. Rubrik sudah dibaca pada section data.\n"
        if text.startswith("## 06"):
            text = "## 06 · Arsitektur S1/S2/S3\n\nInput gabungan diproses encoder sesuai skenario; S3 mempertahankan head per trait dan ScalarMix.\n"
        if text.startswith("## 09"):
            text = "## 09 · Konfigurasi dan tempat hasil\n\nTampilkan LR dan konfigurasi aktual. Rubrik sekarang bagian teks input encoder.\n"
        if text.startswith("## Referensi metode"):
            text = """## Referensi metode
RoBERTa Liu dkk.(2019), BGE-M3 Chen dkk.(2024), attention Vaswani dkk.(2017),
ScalarMix Peters dkk.(2018), AdamW Loshchilov dan Hutter(2019), QWK Cohen(1968),
Gwet AC2 Gwet(2014). Penggabungan teks rubrik adalah pilihan implementasi pengguna.
Keunggulan dibanding encoding rubrik terpisah perlu diuji pada development.
Holdout historis telah digunakan berulang; interpretasi hasil tetap eksploratif.
"""
        cell["source"] = text.splitlines(True)
    canonical = "\n\n".join("".join(c["source"]).rstrip() for c in code_cells)
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"combined-rubric-input-{index:03d}"
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    notebook["metadata"]["colab"]["name"] = NAME
    notebook["metadata"]["aes_final"].update(
        code_sha256=fingerprint,
        parent=PARENT,
        variant="joint_four_fields_sliding",
        input_policy="joint_four_fields_sliding_v1",
    )
    (ROOT / "skripsi_final/notebook" / NAME).write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    )
    (ROOT / "scripts/final_combined_rubric_input.py").write_text(
        runtime.replace("__CODE_SHA256__", fingerprint)
    )
    print(NAME, fingerprint)


if __name__ == "__main__":
    build()
