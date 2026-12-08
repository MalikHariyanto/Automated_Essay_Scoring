"""Reuse the exact E48 Spider reader for the latest, fixed AES Colab source."""

import ast
import base64
import hashlib
import html
import io
import json
import re
import subprocess
import tokenize
import zipfile
from pathlib import Path

from linear_aes_learning_content import (
    ARGUMENTS, DETAILS_UPDATES, GLOSSARY, HYPER_MEANINGS, IMPORTANT,
    PURPOSE_UPDATES, READING, TITLES,
)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PIN = "86450878517f3a3bb418915094bfa60b19133830"
SOURCE_PIN = "7287f040fe2fcad48f3d1e5b0e9b757a6822c89d"
SOURCE_PATH = "skripsi_final/notebook/AES_Kode_1_Concat_Empat_Head_Linear.ipynb"
HTML_PATH = "docs/Belajar_Kode_AES_Empat_Trait.html"
ZIP_PATH = "downloads/Paket_Belajar_AES_Empat_Trait.zip"


def read(pin, path):
    return subprocess.check_output(["git", "show", pin + ":" + path], cwd=ROOT)


def highlighted_lines(text):
    lines = text.split("\n")
    spans = [[] for _ in lines]
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        kind = ("comment" if token.type == tokenize.COMMENT else
                "string" if token.type == tokenize.STRING else
                "number" if token.type == tokenize.NUMBER else
                "keyword" if token.type == tokenize.NAME and token.string in {
                    "def", "class", "if", "elif", "else", "for", "in", "return", "with", "as",
                    "import", "from", "True", "False", "None", "not", "and", "or", "raise",
                    "try", "except", "finally", "while", "yield", "del", "assert", "lambda",
                } else None)
        if not kind:
            continue
        for row in range(token.start[0] - 1, min(token.end[0], len(lines))):
            left = token.start[1] if row == token.start[0] - 1 else 0
            right = token.end[1] if row == token.end[0] - 1 else len(lines[row])
            if right > left:
                spans[row].append((left, right, kind))
    result = []
    for line, parts in zip(lines, spans):
        position, rendered = 0, ""
        for left, right, kind in sorted(parts):
            if left < position:
                continue
            rendered += html.escape(line[position:left])
            rendered += '<span class="syn-' + kind + '">' + html.escape(line[left:right]) + '</span>'
            position = right
        result.append(rendered + html.escape(line[position:]))
    return result


def effective_settings(notebook):
    codes = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    base_node = next(n for n in ast.parse(codes[0]).body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "BASE_CONFIG" for t in n.targets))
    base = ast.literal_eval(base_node.value)
    configure = next(n for n in ast.parse(codes[8]).body if isinstance(n, ast.FunctionDef) and n.name == "configure_scenario")
    scope = {"SCENARIOS": ("S1", "S2", "S3")}
    exec(compile(ast.Module(body=[configure], type_ignores=[]), "pinned configure_scenario", "exec"), scope)
    effective = {scenario: scope["configure_scenario"](base, scenario) for scenario in scope["SCENARIOS"]}
    return base, effective


def process_sections(cells):
    def whole(i):
        c = cells[i]
        return [dict(cell=c["index"], start=1, end=len(c["htmlLines"]))]
    def part(i, first=None, last=None):
        c = cells[i]
        lines = c["source"].split("\n")
        locate = lambda anchor: next(j for j, line in enumerate(lines, 1) if line.startswith(anchor))
        return [dict(cell=c["index"], start=locate(first) if first else 1,
                     end=locate(last) - 1 if last else len(lines))]
    specs = [
        (TITLES[0], "Persiapan", READING[0][0], whole(0)),
        (TITLES[1], "Data dan target", READING[1][0], whole(1)),
        (TITLES[2], "Eksekusi split", READING[2][1], whole(2)),
        ("Input, token, window dan mask", "Definisi fitur", READING[3][2], part(3, None, "def release(")),
        ("Pemuat encoder dan tokenizer", "Definisi encoder", READING[3][1], part(3, "def release(")),
        (TITLES[4], "Definisi ekstraksi fitur", READING[4][1], whole(4)),
        ("ScalarMix setiap encoder", "Definisi model", READING[5][2], part(5, None, "class JointEngine:")),
        ("Mesin, empat MLP dan fusion", "Definisi model", READING[5][0], part(5, "class JointEngine:")),
        ("EMA dan kelompok optimizer", "Definisi training", READING[6][5], part(6, None, "def gwet_ac2(")),
        ("Loss, metrik dan best epoch", "Definisi evaluasi", READING[6][6], part(6, "def gwet_ac2(", "def fit_identity(")),
        ("Cache completed fit dan lima fold", "Definisi validasi", READING[6][7], part(6, "def fit_identity(", "def train_joint(")),
        ("Loop training dan inferensi akhir", "Definisi training", READING[6][2], part(6, "def train_joint(")),
        ("Prediksi per jawaban dan format Excel", "Definisi laporan", READING[7][0], part(7, None, "def save_joint_input_audit(")),
        ("Audit dan ekspor tabel", "Definisi laporan", READING[7][5], part(7, "def save_joint_input_audit(", "def reading_guide(")),
        ("Tabel manusiawi dan paket lengkap", "Definisi laporan", READING[12][1], part(7, "def reading_guide(")),
        (TITLES[8], "Konfigurasi aktif", READING[8][0], whole(8)),
        (TITLES[9], "Eksekusi", READING[9][0], whole(9)),
        (TITLES[10], "Eksekusi", READING[10][0], whole(10)),
        (TITLES[11], "Eksekusi", READING[11][0], whole(11)),
        (TITLES[12], "Eksekusi unduhan", READING[12][1], whole(12)),
        (TITLES[13], "Eksekusi opsional", READING[13][0], whole(13)),
    ]
    processes = [dict(id="process-"+str(i+1), number=i+1, title=title, kind=kind,
                      description=description, ranges=ranges)
                 for i, (title, kind, description, ranges) in enumerate(specs)]
    expected = [(c["index"], n) for c in cells for n in range(1, len(c["htmlLines"])+1)]
    actual = [(r["cell"], n) for p in processes for r in p["ranges"] for n in range(r["start"], r["end"]+1)]
    assert expected == actual
    return processes


def remove_js_function(source, name):
    start = source.index("function " + name + "(")
    position = source.index("{", start)
    depth, quote, escaped = 0, None, False
    for end in range(position, len(source)):
        char = source[end]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return source[:start] + "/* renderer diisi materi notebook terbaru */" + source[end+1:]
    raise ValueError(name)


def build_one():
    raw = read(SOURCE_PIN, SOURCE_PATH)
    notebook = json.loads(raw)
    assert all(not c.get("outputs") for c in notebook["cells"] if c["cell_type"] == "code")
    base, settings = effective_settings(notebook)
    old_notes = ast.parse(read(TEMPLATE_PIN, "scripts/e48_code_notes.py").decode())
    purpose = next(ast.literal_eval(n.value) for n in old_notes.body if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "PURPOSE")
    purpose.update(PURPOSE_UPDATES)
    purpose.update({
        "read_joint_data.find": "Mencari akar kelompok siswa/duplikat dalam struktur union-find.",
        "read_joint_data.union": "Menyatukan dua jawaban ke kelompok yang sama bila siswa/teksnya terhubung.",
        "rubric_excel_descriptors.cell": "Mengambil nilai kolom rubrik dari baris Excel tanpa mengarang kolom yang tidak ada.",
        "curve_svg.get_value": "Memilih nilai loss/metrik dari riwayat epoch yang sesuai untuk kurva; tidak melatih model.",
    })
    chapters, cells, targets = [], [], {}
    code_ordinal = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = source.split("\n")
        notes = {}
        def add(line, title, body, details=None, kind="fundamental"):
            assert 1 <= line <= len(lines)
            if line in notes:
                notes[line]["details"].append([title, body])
                notes[line]["details"].extend(details or [])
                return
            notes[line] = dict(id=f"aes4-{index}-{line}", line=line, title=title, body=body,
                               kind=kind, anchor=lines[line-1].strip(), details=details or [])
        tree = ast.parse(source)
        def walk(node, parent=""):
            next_parent = parent
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                qualified = parent + "." + node.name if parent else node.name
                meaning = purpose.get(qualified, purpose.get(node.name))
                if not meaning:
                    raise ValueError("Missing reviewed explanation: " + qualified)
                target = dict(cell=index, line=node.lineno)
                targets.setdefault(node.name, target)
                targets[qualified] = target
                details = [("Posisi dalam alur", TITLES[code_ordinal])]
                if isinstance(node, ast.FunctionDef):
                    args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    missing = [a.arg for a in args if a.arg not in ARGUMENTS]
                    if missing:
                        raise ValueError((qualified, missing))
                    details.append(("Argumen fungsi, bukan otomatis bobot model", "; ".join(a.arg+" → "+ARGUMENTS[a.arg] for a in args) or "Tidak menerima argumen eksplisit."))
                    details.append(("Signature pada source", "def " + node.name + "(" + ast.unparse(node.args) + ")"))
                    returns = []
                    def own_returns(n):
                        if n is not node and isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                            return
                        if isinstance(n, ast.Return) and n.value:
                            returns.append(ast.unparse(n.value))
                        for child in ast.iter_child_nodes(n):
                            own_returns(child)
                    own_returns(node)
                    if returns:
                        details.append(("Keluaran pada baris return", "; ".join(dict.fromkeys(returns))[:1800]))
                else:
                    details.append(("Cara membaca class", "Class mengelompokkan modul/atribut. __init__ menyiapkan objek; forward memproses tensor saat objek model dipanggil. Tidak semua atribut class merupakan parameter yang dilatih."))
                details.extend(DETAILS_UPDATES.get(qualified, DETAILS_UPDATES.get(node.name, [])))
                add(node.lineno, qualified, meaning, details, "definition")
                next_parent = qualified
            for child in ast.iter_child_nodes(node):
                walk(child, next_parent)
        walk(tree)
        for anchor, title, body in IMPORTANT:
            for line, text in enumerate(lines, 1):
                if anchor in text:
                    add(line, title, body)
        for line, text in enumerate(lines, 1):
            if "BASELINE_HISTORY =" in text:
                add(line, "Konstanta arsip warisan, bukan hasil run ini", "Daftar ini berasal dari source induk. Exporter menghapus tabel Baseline Historis sebelum menulis Excel, sehingga angka ini bukan hasil notebook terbaru. Panel hasil buku sengaja dibiarkan menunggu paket run pengguna.")
            for key, (group, meaning) in HYPER_MEANINGS.items():
                if re.match(r'\s*"'+re.escape(key)+r'"\s*:', text):
                    values = "; ".join(s+"="+str(settings[s].get(key, "tidak dipakai")) for s in settings)
                    add(line, key + " · " + group, meaning, [("Nilai efektif setelah configure_scenario", values)])
        operations = {
            "nn.Linear": ("Linear mempunyai bobot dan bias", "Linear(in,out) memetakan fitur masukan menjadi out fitur. Weight berukuran [out,in] dan bias [out]; ukuran layer adalah hyperparameter, isi bobot/bias dipelajari. Jumlah parameter dengan bias adalah in×out+out."),
            "nn.LayerNorm": ("LayerNorm menormalkan fitur", "Normalisasi per representasi disertai scale/bias trainable. Ini berbeda dari normalisasi L2 fitur BGE dan berbeda dari normalisasi target skor."),
            "nn.Dropout": ("Dropout adalah pengaturan training", "Peluang dropout aktif 0,30 pada head efektif. Aktivasi diacak saat training dan dropout dimatikan oleh model.eval(). Dropout tidak mempunyai bobot trainable sendiri."),
            "nn.GELU": ("GELU menambah non-linearitas", "Aktivasi mengubah respons hidden secara non-linear tanpa menambahkan weight/bias. Tanpa aktivasi, rangkaian Linear hanya memberi pemetaan linear gabungan."),
            "torch.optim.AdamW": ("Optimizer memperbarui parameter", "Parameter trainable dikelompokkan dengan LR masing-masing. AdamW memakai gradien dan statistik langkah; label masuk melalui loss, bukan sebagai argumen fitur model."),
        }
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func)
                if name in operations:
                    title, body = operations[name]
                    details = [("Pemanggilan pada source", ast.unparse(n)[:900])]
                    if name == "nn.Linear" and len(n.args) >= 2:
                        try:
                            dim_in, dim_out = [ast.literal_eval(a) for a in n.args[:2]]
                            if isinstance(dim_in, int) and isinstance(dim_out, int):
                                details.append(("Ukuran parameter layer ini", f"Weight [{dim_out},{dim_in}] dan bias [{dim_out}]. Dengan bias default: {dim_in}×{dim_out}+{dim_out} = {dim_in*dim_out+dim_out:,} parameter. Banyak komponen fitur dan banyak parameter adalah hitungan yang berbeda."))
                        except (ValueError, TypeError):
                            pass
                    add(n.lineno, title, body, details)
        if not notes:
            add(next(i for i, line in enumerate(lines, 1) if line.strip()), TITLES[code_ordinal], READING[code_ordinal][0])
        cells.append(dict(index=index, ordinal=code_ordinal+1, title=TITLES[code_ordinal],
                          role="readable_aes_"+str(code_ordinal+1), source=source,
                          htmlLines=highlighted_lines(source), notes=[notes[k] for k in sorted(notes)],
                          sha256=hashlib.sha256(source.encode()).hexdigest()))
        labels = ["Tujuan bagian", "Input dan representasi", "Mekanisme utama", "Hal yang perlu dibedakan", "Kaitannya dengan penelitian", "Mengikuti tensor", "Aturan evaluasi", "Urutan penggunaan", "Batas interpretasi", "Pemulihan run"]
        chapters.append(dict(title=TITLES[code_ordinal], goal=READING[code_ordinal][0], cells=[index],
                             terms=list(GLOSSARY)[:5] if code_ordinal == 0 else
                             ["ScalarMix", "Fusion", "Head", "Parameter model"] if code_ordinal == 5 else
                             ["Loss", "EMA", "Best epoch", "Refit"] if code_ordinal == 6 else
                             ["Fitur", "Label", "OOF", "Hyperparameter"],
                             flow=["Input", "Proses", "Keluaran"], read=READING[code_ordinal],
                             labels=labels[:len(READING[code_ordinal])]))
        code_ordinal += 1
    assert len(cells) == len(TITLES) == 14
    hyper = []
    only_s3 = {"s3_fusion", "lmf_rank", "lmf_alpha_initial", "lmf_dropout"}
    only_single = set()
    only_bge = {"bge", "bge_max_length", "bge_overlap", "bge_batch", "BGE_encoding_mode"}
    only_roberta = {"roberta", "roberta_max_length", "roberta_overlap", "encoder_lr"}
    def display_setting(scenario, key):
        if ((key in only_s3 and scenario != "S3") or
            (key in only_single and scenario == "S3") or
            (key in only_bge and scenario == "S1") or
            (key in only_roberta and scenario == "S2") or
            (key.startswith("lmf_") and base["architecture_variant"] == 1)):
            return "tidak dipakai pada skenario ini"
        return settings[scenario].get(key, "tidak dipakai")
    for key, (group, meaning) in HYPER_MEANINGS.items():
        hyper.append(dict(key=key, group=group, base=base.get(key, "diatur per skenario"), meaning=meaning,
                          **{s: display_setting(s, key) for s in settings}))
    data = dict(
        cells=cells, chapters=chapters, glossary=GLOSSARY, markdown=[], learningLayout="margin",
        processes=process_sections(cells), screenshotMappings=[], studySnapshot={"native": {}, "books": [], "metrics": []},
        snapshot={}, targets=targets, metrics=[], hyperparameters=hyper,
        studySource=dict(experiment="AES empat trait", commit=SOURCE_PIN, path=SOURCE_PATH,
                         filename=Path(SOURCE_PATH).name, notebook_sha256=hashlib.sha256(raw).hexdigest(),
                         code_sha256=notebook["metadata"]["aes_final"]["code_sha256"],
                         template_commit=TEMPLATE_PIN, results_status="menunggu hasil pengguna"),
        notebookBase64=base64.b64encode(raw).decode(),
        coverage=dict(annotations=sum(len(c["notes"]) for c in cells), code_lines=sum(len(c["htmlLines"]) for c in cells)),
        taxonomy=[
            ["X mentah", "Soal, kunci, empat rubrik, jawaban", "Berubah menurut masukan; bukan bobot jaringan"],
            ["ID token dan mask", "input_ids, attention_mask, mapping", "Disiapkan tokenizer/window untuk tiap input"],
            ["Fitur", "RoBERTa 768; BGE 1024; projection 256; concat 1024", "Dihitung encoder dari input"],
            ["Label", "Bundle.y: empat skor guru", "Acuan loss/evaluasi; tidak dimasukkan ke encoder"],
            ["Parameter model", "Linear.weight/bias, embedding, ScalarMix.logits/gamma", "Diubah optimizer bila requires_grad=True"],
            ["Hyperparameter", "LR, dropout, seed, epoch, hidden size, batch", "Ditetapkan sebelum fit; bukan tensor bobot yang dipelajari"],
            ["Argumen fungsi", "cfg, text, tokenizer, maximum", "Cara Python mengirim objek; artinya mengikuti objek yang dibawa"],
            ["Metadata", "Hash, nama folder, revision, stage", "Mencatat identitas dan peran run"],
        ],
        scenarios=[["S1", "RoBERTa → mean CLS → LayerNorm → 4 MLP trait 768–256–1 + subtotal terpisah", "RoBERTa"],
                   ["S2", "BGE frozen → mean CLS/L2 → LayerNorm → 4 MLP trait 1024–256–1 + subtotal terpisah", "Tidak ada; head/norm dilatih"],
                   ["S3", "RoBERTa + ScalarMix per trait; BGE → proyeksi; concat → empat head + subtotal", "RoBERTa"]],
        architecture=[["Input", "Soal + kunci + empat rubrik + jawaban", "X mentah"],
                      ["RoBERTa", "768 fitur/token", "Parameter pretrained ikut dilatih"],
                      ["BGE-M3", "1024 fitur/token", "Parameter pretrained frozen"],
                      ["ScalarMix S3", "4 logit + gamma × 4 trait = 20 parameter", "Parameter trainable"],
                      ["Proyeksi BGE S3", "1024 → 256 + LayerNorm", "Parameter trainable"],
                      ["Concat S3", "768 + 256 = 1024", "Operasi fitur tanpa bobot"],
                      ["Hidden trait S3", "1024 → 64 per trait", "Parameter trainable"],
                      ["Logit kategori S3", "Isi 5; trait lain 3/3/3", "Distribusi untuk expected score"],
                      ["Label dan output utama", "4 skor guru vs 4 skor prediksi", "Target/prediksi, bukan fitur"],
                      ["Subtotal", "0–10; auxiliary head dan jumlah trait terpisah", "Keluaran tambahan; loss 0,25"]],
        trainingStages=[["TRAIN CV", "1700/1710 jawaban", "Backward dan update bobot"],
                        ["VALIDATION", "430/420 jawaban fold terkait", "Best epoch dan early stopping empat trait"],
                        ["OOF", "2130 prediksi gabungan", "Evaluasi development dari model yang tidak melatih jawaban terkait"],
                        ["REFIT", "2130 development", "Model baru, ceil median best epoch"],
                        ["TEST", "560 jawaban", "Evaluasi model final setelah resep terkunci"]],
        foldPlan=[["CV 1",1700,430,560,"Maks25, patience5"],["CV 2",1700,430,560,"Maks25, patience5"],
                  ["CV 3",1700,430,560,"Maks25, patience5"],["CV 4",1710,420,560,"Maks25, patience5"],
                  ["CV 5",1710,420,560,"Maks25, patience5"],["Refit",2130,0,560,"Ceil median best epoch lima fold"]],
        outputFiles=[["Ringkasan_Penelitian.xlsx", "Tiga skenario, metrik per trait/rata-rata, 18 fit dan jumlah data"],
                     ["S1/S2/S3 · 04_Prediksi_dan_Evaluasi.xlsx", "Guru vs prediksi per trait, error, kategori, benar/salah dan subtotal terpisah"],
                     ["S1/S2/S3 · 05_Riwayat_Pelatihan.xlsx", "CV, refit, best epoch, durasi, metrik per epoch, konfigurasi dan rubrik"],
                     ["Grafik SVG", "Kurva RMSE, loss, Pearson, QWK dan AC2"],
                     ["Konfigurasi / split / audit / NPZ", "Identitas kode, pembagian data, prediksi dan cache untuk pemeriksaan"],
                     ["S1/S2/S3 · refit/model_final_refit.pt", "Bobot EMA model final, bukan checkpoint progres tiap langkah"],
                     ["Hasil_AES_S1_S2_S3.zip", "Satu paket lengkap, satu pemanggilan unduhan setelah ketiga skenario selesai"]],
    )
    variant = base["architecture_variant"]
    data.update(
      taxonomy=[["X mentah","Soal, kunci, jawaban","Dibaca masing-masing tokenizer"],["Fitur","RoBERTa768/BGE1024/proyeksi256/fusion1024","Representasi numerik, bukan skor guru"],["Label","Empat skor guru","Target MSE, bukan token input"],["Parameter model","Bobot Linear, ScalarMix/gamma, attention","Dilatih kecuali backbone BGE"],["Hyperparameter","LR/dropout/hidden/seed/epoch","Ditetapkan sebelum fit"],["Argumen fungsi","cfg/text/path","Objek Python, bukan selalu parameter trainable"]],
      scenarios=[["S1","RoBERTa768 + ScalarMix/attention/mean window → 4 MLP256/linear","RoBERTa"],["S2","BGE frozen1024 + ScalarMix/attention/mean window → 4 MLP256/linear","Pooling/attention/MLP, bukan BGE"],["S3","RoBERTa768+BGEprojection256 → "+("concat" if variant==1 else "concat+alpha×LMF")+"1024 → 4 MLP256/linear","RoBERTa dan modul di atas encoder"]],
      architecture=[["Input","Soal+kunci+jawaban","Tanpa teks rubrik/label guru"],["Tokenisasi","RoBERTa512/128, BGE1024/128","Jalur vocabulary sendiri"],["ScalarMix","4logit+gamma per trait per encoder","20parameter per encoder, S3=40"],["Prompt attention","Query/key64 semua trait termasuk Organisasi","Querysoal, key/valuejawaban"],["Pooling","Mean CLS/context antarwindow","Satu vektor perjawaban/trait"],["Fusion S3", "concat(R768,B256)" if variant==1 else "concat(R768,B256)+alpha×LMF(rank4)","1024 fitur"],["Empat MLP","Fitur→256/GELU/dropout0,30→Linear1","Bobot terpisah"],["Intertrait","Hidden256 membaca tiga trait lain","Residual zero-init"],["Output","N×4 skor linear tanpa sigmoid","Tidak ada head/loss total"],["Checkpoint","Drive setiapfoldselesai","BobotEMA terbaik/prediksi/history/completeSHA"]],
      outputFiles=[["Ringkasan_Penelitian.xlsx","3skenario, pertrait/macro4 dan ringkasan18fit"],["04_Prediksi_dan_Evaluasi.xlsx","Guru/model/error/benarsalah, distribusi, confusion, baselineTRAIN, prediksi luar rubrik"],["05_Riwayat_Pelatihan.xlsx","CV/refit/bestepoch/durasi/LR/alpha/AMP/config/split"],["fold_k/model_fold_terbaik.pt + complete.json","BobotEMA terbaik dan kontrak/hash selesai, tersimpan langsungDrive"],["refit/model_final_refit.pt","Modelakhir4output"],["Hasil_AES_S1_S2_S3.zip","Semua laporan/bobot dalam satuZIP/satuunduhan"]],
      companion="Belajar_Kode_AES_Residual_LMF.html" if variant==1 else "Belajar_Kode_AES_Empat_Trait.html",
      variant=variant,
    )
    template = read(TEMPLATE_PIN, "downloads/Belajar_Kode_E48_MultiTrait.html").decode()
    old_js = re.findall(r"<script>(.*?)</script>", template, re.S)[-1]
    js = old_js
    for name in ["renderGuide", "modelDiagram", "renderOutputs", "renderExcel"]:
        js = remove_js_function(js, name)
    js = js.replace("window.MLPStudy=", (ROOT / "scripts/linear_aes_learning.js").read_text() + "\nwindow.MLPStudy=")
    js = js.replace("PETA HASIL", "PETA PROGRAM").replace("Navigasi proses kode E48", "Navigasi proses kode AES empat trait")
    result = template.replace(old_js, js)
    # Edit visible markup, preserving the exact CSS/SVG and source code payload.
    head_end = result.index('<script id="studyData"')
    prefix, suffix = result[:head_end], result[head_end:]
    styles = re.findall(r"<style>(.*?)</style>", prefix, re.S)
    for i, style in enumerate(styles):
        prefix = prefix.replace(style, f"__PRESERVED_STYLE_{i}__", 1)
    replacements = {
        "CATATAN LAPANGAN / EKSPERIMEN 48": "CATATAN LAPANGAN / AES EMPAT TRAIT",
        "Tiga teks masuk.<br>Empat <em>aspek dinilai.</em>": "Semua X dibaca.<br>Empat <em>trait dipelajari.</em>",
        "Bongkar S3 E48 dari input, encoder, fusion, empat trait dan subtotal sampai evaluasi. Source utuh, catatan per fungsi dan baris, satu meja belajar.": "Ikuti Colab S1–S3 dari input, fitur dan label sampai training, evaluasi dan satu ZIP. Kode utuh dengan sticky note pada fungsi serta baris penting.",
        "S3 · RoBERTa + BGE-M3": "S1 RoBERTa · S2 BGE · S3 Fusion",
        "Resep terpilih · E48_00_control": "Seed 42 · rubrik 0–4 / 0–2",
        "Konfigurasi &amp; hasil E48 →": "Konfigurasi &amp; keluaran →",
        "Konfigurasi & hasil E48 →": "Konfigurasi & keluaran →",
        "Meja belajar · Eksperimen 48": "Meja belajar · Colab terbaru",
        "Source E48 ↗": "Source Colab ↗", "2.688</b>": "2.690</b>",
        "jawaban valid · empat trait": "jawaban · skor nol ikut dibaca", "2.148 / 540": "2.130 / 560",
        "22</b>": "14</b>", "1 resep terpilih": "3 skenario", "E48_00_control": "S1 / S2 / S3",
        "Angka dulu. Baru bongkar mesinnya.": "Input dulu. Ikuti alurnya.",
        "Mulai dari hasil": "Mulai dari input dan istilah", "00 / PETA HASIL": "00 / PETA PROGRAM",
        "03 · Output tersimpan": "03 · Struktur keluaran", "04 · Konfigurasi &amp; hasil": "04 · Konfigurasi &amp; keluaran",
        "04 · Konfigurasi & hasil": "04 · Konfigurasi & keluaran", "E48 / MULTI-TRAIT": "AES / EMPAT TRAIT",
        "Agregat publik · tanpa data siswa": "Source publik · hasil menyusul",
        "Pemilihan E48 memakai minimum RMSE ternormalisasi lima output pada OOF. QWK empat trait tetap dilaporkan terpisah. Hasil satu run tidak membuktikan keunggulan atas S1/S2 atau menghilangkan subjektivitas guru.": "Best epoch memakai RMSE normalisasi empat trait validasi. Tidak ada head atau loss subtotal. Hasil akhir S1/S2/S3 menunggu paket run; source dan catatan belajar tidak menggantikan bukti evaluasi.",
    }
    for old, new in replacements.items():
        prefix = prefix.replace(old, new)
    prefix = re.sub(r"<title>.*?</title>", "<title>Belajar AES Linear · {variant} · Spider Field Notes</title>", prefix)
    prefix = re.sub(r'<p class="source-caption">.*?</p>', '<p class="source-caption">Notebook '+SOURCE_PIN[:7]+', empat head linear dan checkpoint Drive; concat atau residual LMF. Hasil penelitian menyusul. Buku bekerja offline dan tidak menjalankan training.</p>', prefix)
    source_url = "https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/" + SOURCE_PIN + "/" + SOURCE_PATH
    prefix = re.sub(r'https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/[^" ]+\.ipynb', source_url, prefix)
    for i, style in enumerate(styles):
        prefix = prefix.replace(f"__PRESERVED_STYLE_{i}__", style, 1)
    prefix = prefix.replace("{variant}", str(variant))
    prefix = prefix.replace("Empat trait dan subtotal", "Empat trait linear").replace("Empat trait + subtotal", "Empat trait · output linear")
    result = prefix + suffix
    result = re.sub(r'(<script id="studyData"[^>]*>).*?(</script>)',
                    lambda m: m[1] + json.dumps(data, ensure_ascii=False).replace("</", "<\\/") + m[2], result, flags=re.S)
    target = ROOT / HTML_PATH
    target.write_text(result)
    instructions = """BUKU KODE AES EMPAT TRAIT — FORMAT SPIDER E48

Ekstrak ZIP, lalu buka 02_Penjelasan_Kode_AES_Empat_Trait.html di Chrome/Edge/Firefox.
Pilih Kode + sticky note → Layar penuh → Semua blok untuk melihat navigasi per proses.
Sticky note dapat ditampilkan sejajar dengan kode atau satu catatan aktif.
Bab arsitektur menjelaskan fitur/label/parameter/hyperparameter dan S1/S2/S3.
Panel Konfigurasi membedakan nilai dasar dan nilai efektif. Hasil penelitian menyusul.
Notebook sumber disertakan tanpa output. HTML tidak melatih atau menilai jawaban.
Materi bekerja offline; tautan Colab/GitHub memerlukan internet.
"""
    with zipfile.ZipFile(ROOT / ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in [
            ("02_Penjelasan_Kode_AES_Empat_Trait.html", result.encode()),
            (Path(SOURCE_PATH).name, raw), ("BUKA_DULU.txt", instructions.encode()),
        ]:
            info = zipfile.ZipInfo(name, (2026, 12, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    print(HTML_PATH, data["coverage"], len(data["processes"]), "processes;", len(result.encode()), "bytes")
    return data


VARIANTS = {
  1:("skripsi_final/notebook/AES_Kode_1_Concat_Empat_Head_Linear.ipynb","docs/Belajar_Kode_AES_Empat_Trait.html"),
  2:("skripsi_final/notebook/AES_Kode_2_Residual_LMF_Empat_Head_Linear.ipynb","docs/Belajar_Kode_AES_Residual_LMF.html"),
}
def build():
    global SOURCE_PATH, HTML_PATH
    payloads=[]; books={}
    for variant,(SOURCE_PATH,HTML_PATH) in VARIANTS.items():
        books[variant]=build_one()
        payloads += [(Path(HTML_PATH).name,(ROOT/HTML_PATH).read_bytes()),(Path(SOURCE_PATH).name,read(SOURCE_PIN,SOURCE_PATH))]
    text="Ekstrak seluruh ZIP. Buka Belajar_Kode_AES_Empat_Trait.html (concat) atau Belajar_Kode_AES_Residual_LMF.html. Tombol pindah kode bekerja offline jika kedua HTML satu folder. Kedua notebook source versiDrive disertakan. Hasil penelitian menyusul; buku tidak menjalankan training/mountDrive. Sticky note mengikuti seluruhsource dan konfigurasi efektif."
    payloads.append(("BUKA_DULU.txt",text.encode()))
    with zipfile.ZipFile(ROOT/ZIP_PATH,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name,blob in payloads:
            item=zipfile.ZipInfo(name,(2026,12,8,0,0,0));item.compress_type=zipfile.ZIP_DEFLATED;z.writestr(item,blob)
    return books

if __name__=="__main__":build()
