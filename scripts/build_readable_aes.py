"""Build the four-trait selection variant with readable reports and one download."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "e498c2542dc39da148b460888545d8c41d747c98"
NAME = "AES_Final_Empat_Trait_Laporan_Sederhana.ipynb"
SPLIT_SHA = "3de74b74c7fecbedf4a551ff7fb92559b16bd7b976b9b2ea7d406a24ba3f828d"


def read(path):
    return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=ROOT).decode()


def definitions(source):
    return {
        node.name: ast.get_source_segment(source, node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


def build():
    original = read("scripts/final_combined_rubric_input.py")
    notebook = json.loads(
        read("skripsi_final/notebook/AES_Final_Rubrik_Input_Gabungan_S1S2S3.ipynb")
    )
    previous = notebook["metadata"]["aes_final"]["code_sha256"]
    helpers = definitions((ROOT / "scripts/readable_aes_sections.py").read_text())
    original_defs = definitions(original)
    reader = original_defs["read_joint_data"]
    zero_block = """        if any((v == 0 for v in scores)):
            excluded.append({k: record[k] for k in ["ID_Jawaban", "ID_Siswa", "No_Soal"]})
            continue
"""
    assert zero_block in reader
    reader = reader.replace(zero_block, "")
    reader = reader.replace(
        "Skor di luar rubrik setelah pembersihan nol.", "Skor di luar kategori rubrik resmi."
    )
    reader = reader.replace("(2690, 2688, 269, 2)", "(2690, 2690, 269, 0)")
    helpers["read_joint_data"] = reader
    helpers["make_joint_split"] = original_defs["make_joint_split"].replace("seed=2026", "seed=42")
    helpers["pair_content_windows"] = original_defs["pair_content_windows"].replace(
        "    capacity = maximum - tokenizer.num_special_tokens_to_add(pair=False)",
        "    # Hitung token khusus dari template yang benar-benar dipakai membentuk window.\n"
        "    special_tokens = len(tokenizer.build_inputs_with_special_tokens([]))\n"
        "    capacity = maximum - special_tokens",
    )
    exporter = original_defs["export_report"]
    start = exporter.index("    guide = pd.DataFrame(")
    end = exporter.index("    online = np.load(", start)
    exporter = exporter[:start] + "    guide = reading_guide()\n" + exporter[end:]
    start = exporter.index("    excluded_rows = []")
    end = exporter.index("    total_metrics = []", start)
    exporter = exporter[:start] + '    tables04["Semua Jawaban"] = pred.copy()\n' + exporter[end:]
    exporter = exporter.replace(
        '        "Pengecualian Label": pd.DataFrame(bundle.summary["excluded_records"]),\n', ""
    )
    exporter = exporter.replace(
        'group["Total prediksi head"].to_numpy(), 40, 100',
        'group["Total prediksi head"].to_numpy(), 0, 100',
    )
    exporter = exporter.replace(
        "group[column].to_numpy(), 40, 100", "group[column].to_numpy(), 0, 100"
    )
    exporter = exporter[
        : exporter.index('    archive = folder / "AES_Final_Rubrik_Input_Gabungan_Backup.zip"')
    ]
    exporter += '    print("Laporan selesai:", folder)\n    return folder\n'
    exporter = exporter.replace(
        '"Durasi detik": info["seconds"],',
        '"Durasi (menit)": info["seconds"] / 60,\n'
        '                "Jumlah latih": len(info["training_indices"]),\n'
        '                "Jumlah validasi": len(f["indices"]),\n'
        '                "Jumlah uji": len(split["test"]),',
    )
    exporter = exporter.replace(
        '    tables05["Parameter Skenario"] = scenario_settings',
        """    tables05["Parameter Skenario"] = scenario_settings
    tables05["Ringkasan Refit"] = pd.DataFrame([{
        "Tahap": "Refit", "Fold": None, "Best epoch": None,
        "Epoch refit": result["refit_epochs"], "Epoch dijalankan": refit["epochs_completed"],
        "Jumlah latih": len(split["development"]), "Jumlah validasi": 0,
        "Jumlah uji": len(split["test"]), "Durasi (menit)": refit["seconds"] / 60,
    }])
    tables05["Pengaturan Ringkas"] = concise_settings(cfg)
    tables05["Dasar Pemeriksaan Label"] = label_references()""",
    )
    exporter = exporter.replace(
        '    shutil.copyfile(output / "refit" / "model_final_refit.pt", folder / "model_final_refit.pt")\n',
        "",
    )
    helpers["export_report"] = exporter
    removed = {"package_final_results"}

    def rewrite(source):
        lines = source.splitlines(True)
        for node in reversed(ast.parse(source).body):
            name = getattr(node, "name", "")
            if name in helpers:
                lines[node.lineno - 1 : node.end_lineno] = [helpers[name] + "\n"]
            elif name in removed or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "RECONSTRUCT_AES_Dual_Rubrik"
                    for t in node.targets
                )
            ):
                lines[node.lineno - 1 : node.end_lineno] = []
            elif isinstance(node, ast.Assign):
                names = {t.id for t in node.targets if isinstance(t, ast.Name)}
                values = {
                    "TRAITS": 'TRAITS = (("isi", "Skor_Isi", 0, 4), ("organisasi", "Skor_Organisasi", 0, 2), ("kebahasaan", "Skor_Tata_Bahasa", 0, 2), ("mekanik", "Skor_Mekanik", 0, 2))',
                    "JOINT_MIN": "JOINT_MIN = np.zeros(5, dtype=np.float32)",
                    "JOINT_SPAN": "JOINT_SPAN = np.array([4, 2, 2, 2, 10], dtype=np.float32)",
                }
                for key, value in values.items():
                    if key in names:
                        lines[node.lineno - 1 : node.end_lineno] = [value + "\n"]
        source = "".join(lines).replace(previous, "__CODE_SHA256__")
        source = source.replace(
            "AES_Final_Rubrik_Input_Gabungan", "AES_Final_Empat_Trait_Laporan_Sederhana"
        )
        source = source.replace(
            "validation_normalized_RMSE_5outputs", "validation_normalized_RMSE_4traits"
        )
        source = source.replace(
            "Minimum RMSE gabungan lima keluaran pada skala aktif rubrik; aturan E48 dipertahankan.",
            "Minimum RMSE normalisasi gabungan empat trait validasi; subtotal tidak memilih epoch.",
        )
        source = source.replace("| RMSE TRAIN:", "| RMSE 4 trait latih:")
        source = source.replace("| RMSE VALIDATION:", "| RMSE 4 trait validasi:")
        source = source.replace(
            "TRAIN online (hijau), VALIDATION (biru)",
            "Latih saat training (hijau), validasi (biru)",
        )
        source = source.replace("CV fold {f['fold']}", "Validasi fold {f['fold']}")
        source = source.replace('"seed": 44,', '"seed": 42,')
        source = source.replace('cfg["seed"] + number,', 'cfg["seed"],')
        source = source.replace(
            "cfg.update(simple_dropout=0.30, simple_hidden=256)",
            "cfg.update(simple_dropout=0.30, simple_hidden=256,\n"
            '                   single_encoder_architecture="four_independent_trait_mlps_v1")',
        )
        source = source.replace('"selection_rule_unchanged": True,', '"epoch_selection_traits": 4,')
        source = source.replace(
            '"Soal + Jawaban referensi -> Jawaban siswa"',
            '"Soal + Kunci jawaban + Empat rubrik + Jawaban siswa"',
        )
        source = source.replace(
            '"mean paired-window CLS then L2"', '"mean joint-input window CLS then L2"'
        )
        return "\n".join(line.rstrip() for line in source.split("\n"))

    additions = "\n\n".join(value for name, value in helpers.items() if name not in original_defs)
    early_helper = helpers["validate_rubric_categories"]
    runtime = rewrite(original) + "\n\n" + additions + "\n"
    codes = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for index, cell in enumerate(codes):
        source = rewrite("".join(cell["source"]))
        if index == 7:
            source += "\n\n" + additions.replace(early_helper, "") + "\n"
        if index == 1:
            source += "\n" + early_helper + "\nvalidate_rubric_categories(rubric_texts)\n"
        if index == 2:
            source = source.replace(
                "180c76f3773c7f2a2201ab9c4d797a0b6de16252af45cd90b9853c2f8e7fc9fc", SPLIT_SHA
            )
            source = source.replace(
                "Pembagian data berubah dari acuan E48.",
                "Pembagian data berubah dari acuan 2690 jawaban.",
            )
        if index == 12:
            definitions_only = [
                ast.get_source_segment(source, n)
                for n in ast.parse(source).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            ]
            source = (
                "\n\n".join(definitions_only)
                + """

comparison = comparison_reports(ARCHIVES, ROOT / "perbandingan")
final_archive = package_all_results(ROOT, RESULTS, comparison)
download_final_result(final_archive)
"""
            )
        cell.update(source=source.splitlines(True), outputs=[], execution_count=None)
    notebook["cells"][0]["source"] = (
        """# AES — Empat Trait dan Laporan Penelitian

Input: soal → kunci jawaban → empat rubrik → jawaban siswa.
S1 memakai RoBERTa; S2 memakai BGE frozen; S3 memproses input pada kedua encoder
secara terpisah, kemudian menggabungkan fiturnya. Head per trait dan ScalarMix S3 tetap.
S1 dan S2 memakai empat MLP terpisah, masing-masing untuk satu trait. Setiap MLP
berukuran fitur encoder → 256 → 1. Head subtotal tetap menjadi cabang tambahan.

Best epoch dan early stopping hanya memakai **RMSE normalisasi empat trait validasi**.
Subtotal tidak ikut memilih epoch. Head subtotal masih menjadi tugas tambahan dengan
bobot loss 0,25. Epoch refit adalah pembulatan ke atas median best epoch lima fold.
LR RoBERTa 5e-6; modul lain 1e-4. Seed 42 untuk split, setiap fold dan refit;
tidak ada percobaan banyak seed. Pengaturan training lainnya mengikuti versi induk.

Jalankan 14 cell berurutan pada runtime GPU baru. Setelah S1/S2/S3 selesai, **satu ZIP**
berisi ringkasan penelitian, Excel prediksi dan riwayat, grafik, data pemeriksaan,
konfigurasi dan bobot ketiga model otomatis diminta untuk diunduh. Tidak ada pecahan ZIP.
Paket besar karena bobot RoBERTa S1 dan S3 disertakan. BGE frozen dimuat dari checkpoint
asli yang versi dan hash-nya dicatat. Unduhan tetap mengikuti izin browser Colab.

Teks panjang memakai sliding window RoBERTa 512/overlap 128 dan BGE 1024/overlap 128.
Seluruh token tercakup; token di window berbeda tidak mempunyai attention global bersama.
Pada S3, window tanpa soal memakai CLS untuk query konteks.

**Skor rubrik:** Isi 0–4; Organisasi, Kebahasaan dan Mekanik 0–2. Semua 2690 jawaban
digunakan. Skor nol dibaca seperti kategori lain, tidak dihapus atau diganti.
Pemeriksaan tipe/rentang label dilakukan terhadap seluruh jawaban sesuai rubrik guru.
Dasar ilmiah dan batas penerapannya dicantumkan di sheet Data dan Rubrik.
""".splitlines(
            True
        )
    )
    for i, cell in enumerate(notebook["cells"]):
        cell["id"] = f"readable-aes-{i:03d}"
        if cell["cell_type"] == "markdown":
            source = "".join(cell["source"])
            if source.startswith("## 13"):
                source = "## 13 · Ringkasan dan satu unduhan\n\nSemua hasil disatukan ke Hasil_AES_S1_S2_S3.zip, lalu unduhan dipanggil sekali.\n"
            cell["source"] = source.splitlines(True)
    canonical = "\n\n".join("".join(c["source"]).rstrip() for c in codes)
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for cell in notebook["cells"]:
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    notebook["metadata"]["colab"]["name"] = NAME
    notebook["metadata"]["aes_final"].update(
        code_sha256=fingerprint, parent=PARENT, variant="four_trait_selection_readable_reports"
    )
    (ROOT / "skripsi_final/notebook" / NAME).write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    )
    (ROOT / "scripts/final_readable_aes.py").write_text(
        runtime.replace("__CODE_SHA256__", fingerprint)
    )
    print(NAME, fingerprint)


if __name__ == "__main__":
    build()
