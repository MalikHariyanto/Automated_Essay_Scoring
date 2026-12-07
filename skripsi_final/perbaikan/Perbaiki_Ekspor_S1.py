"""Jalankan di runtime notebook yang sama: perbaiki formatter, lalu ekspor S1 saja."""

import ast
import hashlib
import urllib.request

# Ambil hanya fungsi formatter dari versi yang sudah diperbaiki.
_formatter_url = (
    "https://raw.githubusercontent.com/MalikHariyanto/Automated_Essay_Scoring/"
    "9d9e0ff462fd078870f003276044d2a760d97c54/scripts/dual_three.py"
)
_formatter_source = urllib.request.urlopen(_formatter_url, timeout=60).read()
if hashlib.sha256(_formatter_source).hexdigest() != (
    "82539f6a64d59fbea2deb4c6eeda4fed0201c9add49c7ff46481a9555e1e5291"
):
    raise RuntimeError("Source formatter tidak cocok; perbaikan dibatalkan.")

_required = [
    "export_report", "bundle", "split", "bge", "rubric_vectors", "cfg_S1",
    "result_S1", "refit_S1", "train_S1", "test_S1", "DIR_S1",
    "Workbook", "pd", "np", "json", "math", "re", "Font", "PatternFill",
    "Alignment", "METRICS", "OUTPUT_NAMES",
]
_missing = [name for name in _required if name not in globals()]
if _missing:
    raise RuntimeError(
        "Jalankan cell ini di notebook/runtime yang tadi error. Variabel belum tersedia: "
        + ", ".join(_missing)
        + ". Jangan Run all untuk memperbaiki ekspor."
    )

_formatter = next(
    node for node in ast.parse(_formatter_source).body
    if isinstance(node, ast.FunctionDef) and node.name == "write_workbook"
)
exec(
    compile(ast.Module(body=[_formatter], type_ignores=[]), "formatter_ekspor_saja", "exec"),
    globals(),
)

# Gunakan prediksi yang sudah selesai. Tidak menjalankan CV, refit, atau TEST ulang.
ARCHIVES = globals().get("ARCHIVES", {})
RESULTS = globals().get("RESULTS", {})
ARCHIVES["S1"] = export_report(
    bundle, split, bge, rubric_vectors, cfg_S1,
    result_S1, refit_S1, train_S1, test_S1, DIR_S1,
)
RESULTS["S1"] = {"cfg": cfg_S1, "folder": DIR_S1}
print("Ekspor S1 selesai:", ARCHIVES["S1"])
print("Lanjutkan section S2, lalu S3. Jangan ulang section S1 atau Run all.")
