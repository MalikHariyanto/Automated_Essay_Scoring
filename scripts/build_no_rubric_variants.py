"""Build two native four-trait linear notebooks differing in S3 fusion only."""

import ast
import hashlib
import json
import pprint
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = "ca0b597ed7a0ca900f470c5f88b8d90d69911cd5"
SOURCE = "skripsi_final/notebook/AES_Final_Empat_Trait_Laporan_Sederhana.ipynb"
NAMES = {
    1: "AES_Kode_1_Concat_Empat_Head_Linear.ipynb",
    2: "AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb",
}


def read(path):
    return subprocess.check_output(
        ["git", "show", PARENT + ":" + path], cwd=ROOT
    ).decode()


def definitions(source):
    return {
        n.name: ast.get_source_segment(source, n)
        for n in ast.parse(source).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }


def build():
    source = read("scripts/final_readable_aes.py")
    old = definitions(source)
    helpers = definitions((ROOT / "scripts/no_rubric_variant_sections.py").read_text())
    window = old["pair_content_windows"]
    a = window.index("    rubric = cfg.get(")
    b = window.index("    sections = [", a)
    window = window[:a] + window[b:]
    window = window.replace(
        '        ("rubric", "\\nRubrik penilaian:\\n", "\\n\\n".join(rubric[name] for name, *_ in TRAITS)),\n',
        "",
    )
    assert "join(rubric" not in window
    helpers["pair_content_windows"] = window
    for name in ["check_report_inputs", "evaluate_saved_model"]:
        helpers[name] = old[name].replace("(len(indices), 5)", "(len(indices), 4)")
    loss = old["train_joint"]
    loss = loss.replace("np.zeros(3, dtype=float)", "np.zeros(2, dtype=float)")
    loss = loss.replace("loss, tl, sl = joint_loss", "loss, tl = joint_loss")
    loss = loss.replace(
        "[loss.item(), tl.item(), sl.item()]", "[loss.item(), tl.item()]"
    )
    loss = loss.replace('            "subtotal_loss": sums[2] / len(training),\n', "")
    loss = loss.replace(
        '        row["best_epoch_so_far"] = best_epoch',
        '        row["lmf_alpha"] = float(model.fusion.alpha.detach().cpu()) if hasattr(model, "fusion") else None\n        row["best_epoch_so_far"] = best_epoch',
    )
    loss = loss.replace(
        '        "BGE_encoder_trained": False,',
        '        "BGE_encoder_trained": False,\n        "lmf_alpha_inference": float(ema.model.fusion.alpha.detach().cpu()) if hasattr(ema.model, "fusion") else None,',
    )
    assert "subtotal_loss" not in loss and "sl.item" not in loss
    helpers["train_joint"] = loss
    cache = old["cached_training"].replace(
        "        torch.save(", "        save_checkpoint_atomic("
    )
    cache = cache.replace(
        '    else:\n        np.savez_compressed(folder / "validation.npz", prediction=prediction)',
        """    else:
        save_checkpoint_atomic(
            {"state_dict": state, "cfg": cfg, "code": CODE_SHA256, "inference_weights": "ema", "best_epoch": info["best_epoch"]},
            folder / "model_fold_terbaik.pt",
        )
        names.append("model_fold_terbaik.pt")
        np.savez_compressed(folder / "validation.npz", prediction=prediction)""",
    )
    cache = cache.replace(
        '        return (p, record["info"])',
        '        print("Checkpoint selesai dimuat; training dilewati:", folder.name, flush=True)\n        return (p, record["info"])',
    )
    cache = cache.replace(
        "    return (prediction, info)",
        '    print("Checkpoint tersimpan:", folder, flush=True)\n    return (prediction, info)',
    )
    assert "model_fold_terbaik.pt" in cache
    helpers["cached_training"] = cache
    metrics = old["four_metrics"].replace(
        "((actual - predicted) / (high - low)) ** 2", "(actual - predicted) ** 2"
    )
    metrics = metrics.replace(
        '        "RMSE": rmse,',
        '        "RMSE": rmse,\n        "RMSE Normalisasi": rmse / (high - low),',
    )
    helpers["four_metrics"] = metrics
    helpers["readable_frame"] = old["readable_frame"].replace(
        '"RMSE": "RMSE (0–1)"', '"RMSE": "RMSE (poin)"'
    )
    mapped = helpers["readable_frame"]
    start = mapped.index("    for suffix, label in [")
    end = mapped.index("    return frame.rename", start)
    helpers["readable_frame"] = mapped[:start] + mapped[end:]
    curve = old["curve_svg"].replace("{kind} — Latih", "{label} — Latih")
    curve = curve.replace(
        "    out = [",
        '    label = "RMSE normalisasi" if kind == "RMSE" else kind\n    out = [',
    )
    start = curve.index("        upper = max(")
    end = curve.index("        out.append(", start)
    curve = (
        curve[:start]
        + """        all_values = [get_value(h, validation) for h in hist for validation in [False, True]]
        finite_values = [float(v) for v in all_values if v is not None and math.isfinite(v)]
        upper = 1.0 if kind in ["Pearson", "QWK", "Gwet AC2"] else max(finite_values + [0.1]) * 1.05
"""
        + curve[end:]
    )
    helpers["curve_svg"] = curve
    # Keep source data, split, category mapping, EMA, cache seals and download logic.
    removed = {
        "IndependentTraitHeads",
        "PromptAwareHeads",
        "MultiTraitModel",
        "FusionJoint",
        "SingleEncoderJoint",
        "optimizer_groups",
        "e48_optimizer_groups",
        "paired_pretrained_values",
        "readable_history",
    }
    extra = (
        "\n\n".join(
            helpers[n] for n in helpers if n not in old and n != "prepare_run_folder"
        )
        + "\n"
    )
    sha_old = next(
        ast.literal_eval(n.value)
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "CODE_SHA256" for t in n.targets)
    )

    def rewrite(value, variant):
        lines = value.splitlines(True)
        for n in reversed(ast.parse(value).body):
            name = getattr(n, "name", "")
            if name in helpers:
                lines[n.lineno - 1 : n.end_lineno] = [helpers[name] + "\n"]
            elif name in removed:
                lines[n.lineno - 1 : n.end_lineno] = []
            elif isinstance(n, ast.Assign):
                keys = {getattr(t, "id", "") for t in n.targets}
                if "ROOT" in keys:
                    lines[n.lineno - 1 : n.end_lineno] = [
                        helpers["prepare_run_folder"]
                        + "\n\nROOT = prepare_run_folder("
                        + repr(Path(NAMES[variant]).stem)
                        + ")\n"
                    ]
                elif "OUTPUT_NAMES" in keys:
                    lines[n.lineno - 1 : n.end_lineno] = [
                        'OUTPUT_NAMES = ["isi", "organisasi", "kebahasaan", "mekanik"]\n'
                    ]
                elif "JOINT_MIN" in keys:
                    lines[n.lineno - 1 : n.end_lineno] = [
                        "JOINT_MIN = np.zeros(4, dtype=np.float32)\n"
                    ]
                elif "JOINT_SPAN" in keys:
                    lines[n.lineno - 1 : n.end_lineno] = [
                        "JOINT_SPAN = np.array([4, 2, 2, 2], dtype=np.float32)\n"
                    ]
                elif "BASELINE_HISTORY" in keys:
                    lines[n.lineno - 1 : n.end_lineno] = ["BASELINE_HISTORY = []\n"]
                elif "BASE_CONFIG" in keys:
                    cfg = ast.literal_eval(n.value)
                    for k in ["total_loss_weight", "total_head_lr"]:
                        cfg.pop(k, None)
                    cfg.update(
                        architecture_variant=variant,
                        trait_hidden=256,
                        output_parameterization="four_independent_linear_scores",
                    )
                    lines[n.lineno - 1 : n.end_lineno] = [
                        "BASE_CONFIG = "
                        + pprint.pformat(cfg, width=96, sort_dicts=False)
                        + "\n"
                    ]
        value = "".join(lines).replace(sha_old, "__CODE_SHA256__")
        value = value.replace(
            "AES_Final_Empat_Trait_Laporan_Sederhana", Path(NAMES[variant]).stem
        )
        for a, b in [
            (
                "joint_four_fields_sliding_v1",
                "question_reference_answer_full_windows_v1",
            ),
            ("Soal, kunci, empat rubrik, jawaban", "Soal, kunci, jawaban"),
            (
                "Soal + Kunci jawaban + Empat rubrik + Jawaban siswa",
                "Soal + Kunci jawaban + Jawaban siswa",
            ),
            (
                "soal → kunci → empat rubrik → jawaban siswa",
                "soal → kunci → jawaban siswa",
            ),
            ('rubric_input="combined_text"', 'rubric_input="reference_only"'),
            (
                "S3 — Gabungan encoder — dual rubrik concat",
                "S3 — Fusion " + ("concat" if variant == 1 else "residual LMF"),
            ),
        ]:
            value = value.replace(a, b)
        return value

    notes = [
        "## 01 · Persiapan\n\nPaket, seed42 dan konfigurasi awal. Konfigurasi efektif ditetapkan pada bagian09.",
        "## 02 · Data dan rubrik\n\nSkor guru menjadi empat target. Seluruh2690 jawaban dipakai, termasuk skor0. Deskriptor rubrik hanya acuan/laporan.",
        "## 03 · Split\n\nKelompok siswa/duplikat dipisahkan.2130 development/560TEST; lima fold yang sama untuk semua skenario.",
        "## 04 · Tokenisasi masing-masing encoder\n\nSoal+kunci+jawaban. Tokenizer checkpoint masing-masing; RoBERTa512/128, BGE1024/128. Kapasitas dihitung dari template token khusus aktual.",
        "## 05 · Jalur BGE frozen\n\nHidden states dihitung saat forward karena pooling/ScalarMix/attention di atasnya belajar. Tidak memakai cache satu vektor lama.",
        "## 06 · Empat head linear dan fusion\n\nScalarMix dan prompt attention untuk semua trait pada setiap encoder yang dipakai, mean antarwindow, empat MLP256/GELU/dropout0,30, intertrait attention, Linear256→1. Tidak ada head total.",
        "## 07 · Training dan evaluasi\n\nMSE normalisasi empat trait, AdamW, EMA, early stopping pooled RMSE normalisasi4trait. Metrik hasil memakai skor per trait; macro adalah rata-rata empat nilai metrik.",
        "## 08 · Laporan\n\nPrediksi guru/model, RMSE poin dan normalisasi, Pearson/QWK/AC2 per trait, macro, distribusi skor, confusion matrix, baseline TRAIN, CV/refit/bestepoch/durasi.",
        "## 09 · Konfigurasi skenario\n\nSemua modul non-encoder belajar dengan LR1e-4; RoBERTa5e-6; BGE frozen. Tidak ada HPO atau sweep seed.",
        "## 10 · S1 — RoBERTa\n\nLima CV → refit → TRAIN final → TEST → Excel. S1 tidak memuat BGE.",
        "## 11 · S2 — BGE frozen\n\nLima CV → refit → TRAIN final → TEST → Excel. S2 tidak memuat RoBERTa.",
        "## 12 · S3 — Dua jalur encoder\n\nSetiap encoder memakai tokenizer sendiri. Kedua fitur baru berinteraksi setelah encoding dan pooling.",
        "## 13 · Satu ZIP dan unduhan otomatis\n\nSeluruh hasil/bobot tiga model dalam satu ZIP. Satu pemanggilan download; tanpa pecahan atau dropdown.",
        "## 14 · Prediksi baru\n\nIsi soal, kunci, jawaban. Skor guru tidak diperlukan saat inferensi.",
    ]
    for variant in [1, 2]:
        book = json.loads(read(SOURCE))
        codes = [c for c in book["cells"] if c["cell_type"] == "code"]
        for i, cell in enumerate(codes):
            cell["source"] = rewrite("".join(cell["source"]), variant)
            if i == 5:
                cell["source"] += "\n\n" + extra
            cell["outputs"] = []
            cell["execution_count"] = None
        intro = f"""# Kode {variant} · {'Concat' if variant==1 else 'Residual LMF'} · Empat head linear

Input: **soal → kunci jawaban → jawaban siswa**, tanpa deskriptor rubrik di encoder.
Rubrik tetap menentukan kategori Isi0–4 dan Organisasi/Kebahasaan/Mekanik0–2.
Empat skor guru menjadi target loss. Tidak ada head atau loss skor total.

S1=Indonesian RoBERTa fine-tuned768. S2=BGE-M3 frozen1024. S3=keduanya pada jalur/tokenizer
masing-masing. BGE1024→proyeksi256+LayerNorm; RoBERTa768+256 menghasilkan fitur1024.
RoBERTa512token/overlap128; BGE1024/128. Semua token dicakup; antarwindow tidak ada
attention global. Kapitalisasi/ejaan/tanda baca/paragraf tetap dipertahankan.

**Modul yang sama:** ScalarMix4layer+gamma pertrait perencoder; prompt attention64
untuk seluruhtrait (termasukOrganisasi), meanCLS dan meancontext antarwindow. Query
dari soal/fallbackCLS, key/value dari bagianjawaban. Window tanpa jawaban memberi
contextnol. Empat MLP terpisah fitur→256/GELU/dropout0,30→intertraitattention256→Linear1.
Output tidak dibatasi; tidak ada sigmoid. Lebar masuk S1=768, S2/S3=1024.
Residual prompt/intertrait mulai0, lalu belajar. Intertrait membuat empat prediksi
saling terkait walaupun bobot MLPnya berbeda.

"""
        if variant == 1:
            intro += "**Fusion S3 kode1:** concat(R768,B256).\n\n"
        else:
            intro += """**Fusion S3 kode2:** concat(R768,B256) + alpha×LMF(R768,B256), rank4, output1024.
Alpha awal0. LMF menambahkan interaksi faktor kedua jalur; bukan pengganti encoder.
Output interaksi L2×sqrt(1024) agar skalanya sebanding dengan fitur concat LayerNorm,
dropout0,30. Residual berbasis concat ini adaptasi proyek, bukan persamaan residual
RoBERTa-only pada notebook teman. Modulbaru dibuat dalam fork_rng: bobot/forward awal
komponen bersama sama dengan kode1; setelah training hasil dapat berbeda.
Rujukan prinsip LMF: Liu dkk.(2018), Efficient Low-rank Multimodal Fusion With
Modality-Specific Factors, ACL, https://aclanthology.org/P18-1209/ . Rank/skala/inisialisasi
lokal belum terbukti optimum untuk AES.\n\n"""
        intro += """S1/S2 identik pada kedua notebook. Hanya fusion S3 yang berbeda; bentuk empat MLP tetap.
BGE frozen dibagi antara model online/EMA di luar model trainable, agar tidak diduplikasi.
ScalarMix/attention BGE perlu hidden states saat fit/inferensi; ini lebih lambat daripada
cache satu vektor BGE. Bobot pretrained BGE dimuat dari revision terpin, tidak ikut ZIP.

**Training:** seed42; split2130dev/560TEST, lima fold; LRRoBERTa5e-6/lain1e-4;
AdamW/weightdecay0,03/warmup0,10/clip1; batch8/micro1; maksimal25epoch/patience5;
EMAmax0,99/offset10. Loss meanMSE normalisasi4trait. Bestepoch pooledRMSEnormalisasi4trait;
refit ceilmedian5bestepoch. TEST tidak memilih epoch. Tidak ada sweep/HPO baru.
LMF alpha memakai LR1e-4 tanpa weightdecay; faktor lainnya mengikuti modul lain.

**Laporan:** RMSEpoin/normalisasi, Pearson/QWK/AC2 pertrait; macro=rata-rata4metrik.
PooledOOF dihitung ulang pertrait; CVmean/SD terpisah. Prediksi linear tanpa clip untuk
RMSE/Pearson; clip salinan dan kategori terdekat (tie ke bawah) hanya untukQWK/AC2.
Jumlah4prediksi hanya informasi total, bukan output/loss/metrik kelima.

Semua hasil, Excel prediksi/history, grafik, konfigurasi dan bobotfinal3model masuk
**satu ZIP dengan satu download otomatis**. Browser mengatur transfernya. RunAll14cell
berurutan di runtimeGPU baru; jangan mencampur definisi dua notebook. Selesai-fit dapat
direuse. Pada Colab, folder kerja langsung di Google Drive/MyDrive/AES_Empat_Trait_Linear.
Saat pertama jalan, izinkan mount Drive. Setiap fold selesai menyimpan bobot EMA terbaik,
prediksi validasi/latih, riwayat, config dan complete.json dengan hash. Refit dan prediksi
final juga tersimpan di Drive. Setelah reconnect: buka notebook yang sama, mount Drive,
RunAll berurutan; fit/prediksi selesai dimuat dan dilewati otomatis. Fold yang terputus
sebelum complete.json akan diulang, bukan seluruh fold. Jangan ganti konfigurasi saat resume.
Ini checkpoint per fold selesai, bukan optimizer/RNG tengah epoch. Tidak menjaminQWKnaik.
Proposal §3.5–3.6 menjadi konteks; empathead/modulattention/LMF dan data aktual ini
merupakan pengembangan yang perlu ditulis dalam revisi metode.
"""
        newcells = [{"cell_type": "markdown", "metadata": {}, "source": intro}]
        for i, c in enumerate(codes):
            newcells += [
                {"cell_type": "markdown", "metadata": {}, "source": notes[i]},
                c,
            ]
        for i, c in enumerate(newcells):
            c["id"] = f"linear-{variant}-{i:03d}"
        canonical = "\n\n".join(c["source"].rstrip() for c in codes)
        fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        for c in newcells:
            c["source"] = (
                c["source"].replace("__CODE_SHA256__", fingerprint).splitlines(True)
            )
        book["cells"] = newcells
        book["metadata"]["colab"]["name"] = NAMES[variant]
        book["metadata"]["aes_final"].update(
            code_sha256=fingerprint,
            parent=PARENT,
            variant=f"four_linear_heads_fusion_{variant}",
            rubric_in_encoder=False,
            output_count=4,
        )
        (ROOT / "skripsi_final/notebook" / NAMES[variant]).write_text(
            json.dumps(book, ensure_ascii=False, indent=1) + "\n"
        )
        runtime = (
            rewrite(source, variant)
            + "\n\n"
            + extra
            + "\n\n"
            + helpers["prepare_run_folder"]
            + "\n"
        )
        assert not any(
            isinstance(n, ast.Call)
            and (getattr(n.func, "attr", "").lower() == "sigmoid")
            for n in ast.walk(ast.parse(runtime))
        )
        (ROOT / f"scripts/final_no_rubric_kode{variant}.py").write_text(
            runtime.replace("__CODE_SHA256__", fingerprint)
        )
        print(NAMES[variant], fingerprint)


if __name__ == "__main__":
    build()
