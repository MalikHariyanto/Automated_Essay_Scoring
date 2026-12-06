"""Build a new 14-process notebook with explicit rubric input in all three scenarios."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path
import black

ROOT = Path(__file__).resolve().parents[1]
PARENT = "9d9e0ff462fd078870f003276044d2a760d97c54"
NAME = "AES_Final_Dual_Rubrik_S1S2S3.ipynb"


def formatted(text):
    return black.format_str(text, mode=black.Mode(line_length=100))


def load(path):
    return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=ROOT).decode()


class Rewrite(ast.NodeTransformer):
    def __init__(self, additions, download):
        self.additions = additions
        self.download = download

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = node.value.replace(
                "AES_Dual_Rubrik_S1S2S3", "AES_Final_Rubrik_Per_Skenario"
            )
            node.value = node.value.replace(
                "AES_Dual_Rubrik_Backup.zip", "AES_Final_Rubrik_Backup.zip"
            )
            if node.value == "E48_DUAL_RUBRIC":
                node.value = "AES_FINAL_RUBRIC_PER_SCENARIO"
        return node

    def visit_If(self, node):
        if "find_spec" in ast.unparse(node.test) and "ipywidgets" in ast.unparse(node.test):
            return None
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        if node.name == "JointEngine":
            forward = next(n for n in node.body if getattr(n, "name", "") == "forward")
            for index, statement in enumerate(forward.body):
                if isinstance(statement, ast.Assign) and any(
                    getattr(t, "id", "") == "kwargs" for t in statement.targets
                ):
                    forward.body[index : index + 1] = ast.parse("""kwargs={'n_essays':len(ids)}
if self.cfg['scenario']!='S1':
    kwargs['bge']=self.bge[ids].to(self.device)
""").body
                    break
        node = self.generic_visit(node)
        if node.name == "SingleEncoderJoint":
            return [
                node,
                ast.parse(ast.unparse(self.additions["RubricSingleEncoderJoint"])).body[0],
            ]
        return node

    def visit_FunctionDef(self, node):
        if node.name in ["make_joint_model", "configure_scenario", "predict_answer"]:
            nodes = [ast.parse(ast.unparse(self.additions[node.name])).body[0]]
            if node.name == "configure_scenario":
                nodes.append(
                    ast.parse(ast.unparse(self.additions["scenario_settings_table"])).body[0]
                )
            return nodes
        if node.name == "save_dual_rubric_vectors":
            return ast.parse(ast.unparse(self.additions["save_rubric_representations"])).body[0]
        if node.name == "download_final_result":
            return ast.parse(ast.unparse(self.download)).body[0]
        if node.name == "export_report":
            for index, statement in enumerate(node.body):
                if isinstance(statement, ast.Assign) and any(
                    getattr(t, "id", "") == "scenario_settings" for t in statement.targets
                ):
                    statement.value = ast.parse(
                        "scenario_settings_table(BASE_CONFIG)", mode="eval"
                    ).body
                if isinstance(statement, ast.If) and any(
                    isinstance(n, ast.Call)
                    and getattr(n.func, "id", "") == "save_dual_rubric_vectors"
                    for n in ast.walk(statement)
                ):
                    node.body[index] = ast.parse(
                        "save_rubric_representations(cfg,rubric,output,folder)"
                    ).body[0]
                if (
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Call)
                    and getattr(statement.value.func, "attr", "") == "savez_compressed"
                    and "frozen_bge_for_audit.npz" in ast.unparse(statement)
                ):
                    node.body[index] = ast.If(
                        test=ast.parse("cfg['scenario']!='S1'", mode="eval").body,
                        body=[statement],
                        orelse=[],
                    )
        return self.generic_visit(node)


def build():
    parent = json.loads(load("skripsi_final/notebook/AES_Dual_Rubrik_S1S2S3.ipynb"))
    old_sha = parent["metadata"]["aes_final"]["code_sha256"]
    additions = {
        n.name: n
        for n in ast.parse((ROOT / "scripts/final_rubric_scenarios_sections.py").read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }
    download = next(
        n
        for n in ast.parse((ROOT / "scripts/st3_dual_sections.py").read_text()).body
        if getattr(n, "name", "") == "download_final_result"
    )
    cells = []
    for cell in parent["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            cells.append({**cell, "source": text.splitlines(True)})
            continue
        tree = ast.parse(text.replace(old_sha, "__CODE_SHA256__"))
        tree = Rewrite(additions, download).visit(tree)
        ast.fix_missing_locations(tree)
        # Give the model table the actual new rubric policies, without instantiating encoders.
        if any(
            isinstance(n, ast.ClassDef) and n.name == "RubricSingleEncoderJoint" for n in tree.body
        ):
            for i, node in enumerate(tree.body):
                if (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", "") == "display"
                ):
                    tree.body[i] = ast.parse(
                        """display(pd.DataFrame([
{'Skenario':'S1','Esai':'RoBERTa768','Rubrik':'RoBERTa768 trainable','Modul':'attention per trait'},
{'Skenario':'S2','Esai':'BGE1024 frozen','Rubrik':'BGE1024 frozen','Modul':'interaksi fitur64 per trait'},
{'Skenario':'S3','Esai':'concat768+256','Rubrik':'concat1024+768','Modul':'query64 per trait'}]))"""
                    ).body[0]
        for i, node in list(enumerate(tree.body)):
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") in ["cfg_S1", "cfg_S2", "cfg_S3"] for t in node.targets
            ):
                var = node.targets[0].id
                tree.body.insert(
                    i + 1, ast.parse(f"print('Encoder rubrik:',{var}['rubric_encoder'])").body[0]
                )
                break
        ast.fix_missing_locations(tree)
        source = formatted(ast.unparse(tree))
        cells.append(
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": source.rstrip().splitlines(True),
            }
        )
    cells[0]["source"] = ("""# AES Final — Rubrik Per Skenario — S1 / S2 / S3

| Skenario | Vektor esai | Vektor rubrik | Yang dilatih |
|---|---|---|---|
| S1 | RoBERTa768 | RoBERTa768 per trait | RoBERTa + MLP + rubric attention |
| S2 | BGE1024 | BGE1024 per trait | MLP + interaksi rubrik; BGE frozen |
| S3 | RoBERTa768 dan BGE1024→256, lalu concat1024 | RoBERTa768 dan BGE1024, lalu concat1792 | RoBERTa + projection + head/query; BGE frozen |

**Empat rubrik aspek yang sama dibaca sesuai encoder masing-masing skenario.** S1 tidak memakai vektor BGE. S2 tidak memiliki encoder RoBERTa. Pada S3 kedua encoder membaca teks melalui jalur sendiri; vektor BGE tidak menjadi input encoder RoBERTa. Interaksi dimulai setelah representasi terbentuk.

Target: empat skor trait + satu head subtotal per jawaban. Evaluasi utama: **rata-rata metrik empat trait**, bukan QWK total siswa. Semua skenario dilatih baru:5CV→refit→TEST. Belum ada hasil atau jaminan peningkatan QWK. Ini perbandingan konfigurasi sistem dengan dukungan rubrik, bukan isolasi efek concat saja.

**Cara belajar/run:** satu cell untuk satu proses. Jalankan section berurutan di runtime GPU baru. Dataset dan rubrik otomatis dari GitHub; dua label nol tetap di sumber dan dipisahkan kode. Maks25epoch/patience5, tanpa pencarian hyperparameter baru. Total15CV+3refit. Jangan mengganti hasil lama dengan angka varian yang belum dijalankan.
""").splitlines(True)
    for cell in cells:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        text = text.replace(
            "Seluruh class model di satu cell. S1/S2 baseline satu encoder; S3 dual rubrik dan concat.",
            "Seluruh class model di satu cell. Kelas dasar MLP tetap ada; model aktual S1/S2 memakai RubricSingleEncoderJoint. S3 memakai FusionJoint. Rubrik dibaca encoder skenario masing-masing.",
        )
        text = text.replace(
            "Konfigurasi transfer S1/S2 dan resep S3 dijelaskan terpisah; tidak ada HPO baru.",
            "S1/S2: nilai training transfer Trial60 + modul rubrik baru, bukan baseline E47 identik. S3: resep E48 dual rubrik. Tidak ada HPO baru.",
        )
        if text.startswith("## Referensi"):
            text = text.replace("## Referensi — Referensi metode", "## Referensi metode")
            text += """

Rubric attention S1 memakai scaled dot-product attention (Vaswani dkk.,2017) dan residual skor per trait. S2 memakai interaksi element-wise fitur esai/rubrik yang telah diproyeksikan ke64, sebagai adaptasi lokal modulasi fitur; rujukan umum Perez dkk.(2018), *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI, arXiv:1709.07871. Implementasi S2 bukan replika FiLM penuh atau klaim metode paper AES terbukti optimal. Readout baru dimulai nol; query/proyeksi dilatih melalui loss guru. Tambahan parameter terhadap baseline E47: S1 248.832, S2 278.784; S3 dual rubrik +196.608 terhadap E48final. Head subtotal tetap terpisah; guru satu-satunya target penilaian.
"""
        cell["source"] = text.splitlines(True)
    canonical = "\n\n".join(
        "".join(c["source"]).rstrip() for c in cells if c["cell_type"] == "code"
    )
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    for i, cell in enumerate(cells):
        cell["id"] = f"rubric-scenarios-{i:03d}"
        cell["source"] = [s.replace("__CODE_SHA256__", fingerprint) for s in cell["source"]]
    parent["cells"] = cells
    parent["metadata"]["colab"]["name"] = NAME
    parent["metadata"]["aes_final"].update(
        code_sha256=fingerprint,
        parent=PARENT,
        variant="rubric_input_each_scenario",
        scenarios_trained=["S1", "S2", "S3"],
        new_parameters={"S1": 248832, "S2": 278784, "S3": 196608},
        rubric_encoders={"S1": "RoBERTa trainable", "S2": "BGE frozen", "S3": "both; concat1792"},
    )
    (ROOT / "skripsi_final/notebook" / NAME).write_text(
        json.dumps(parent, ensure_ascii=False, indent=1) + "\n"
    )
    tree = Rewrite(additions, download).visit(
        ast.parse(load("scripts/dual_three.py").replace(old_sha, "__CODE_SHA256__"))
    )
    ast.fix_missing_locations(tree)
    runtime = formatted(ast.unparse(tree)).replace("__CODE_SHA256__", fingerprint)
    (ROOT / "scripts/final_rubric_scenarios.py").write_text(runtime)
    print(
        "Built",
        len(cells),
        "cells;",
        sum(c["cell_type"] == "code" for c in cells),
        "code;",
        fingerprint,
    )


if __name__ == "__main__":
    build()
