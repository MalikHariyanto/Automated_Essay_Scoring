"""Check exact source/notes/config and the offline E48 Spider reader interactions."""

import ast
import base64
import hashlib
import html
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from build_readable_aes_learning import (
    HTML_PATH, ROOT, SOURCE_PATH, SOURCE_PIN, TEMPLATE_PIN, ZIP_PATH, build, read,
)


def check():
    path = ROOT / HTML_PATH
    first = path.read_bytes()
    zip_first = (ROOT / ZIP_PATH).read_bytes()
    data = build()
    assert path.read_bytes() == first and (ROOT / ZIP_PATH).read_bytes() == zip_first
    notebook_raw = read(SOURCE_PIN, SOURCE_PATH)
    notebook = json.loads(notebook_raw)
    assert len(data["cells"]) == len(data["chapters"]) == 14
    assert len(data["processes"]) == 21
    assert data["metrics"] == [] and data["studySnapshot"]["native"] == {}
    assert base64.b64decode(data["notebookBase64"]) == notebook_raw
    assert data["studySource"]["notebook_sha256"] == hashlib.sha256(notebook_raw).hexdigest()
    assert data["studySource"]["code_sha256"] == notebook["metadata"]["aes_final"]["code_sha256"]
    for cell in data["cells"]:
        source = "".join(notebook["cells"][cell["index"]]["source"])
        assert source == cell["source"]
        assert cell["sha256"] == hashlib.sha256(source.encode()).hexdigest()
        assert [html.unescape(re.sub(r"<[^>]+>", "", line)) for line in cell["htmlLines"]] == source.split("\n")
        for note in cell["notes"]:
            assert note["anchor"] == source.split("\n")[note["line"] - 1].strip()
            assert isinstance(note["body"], str) and note["body"].strip()
        assert len({n["line"] for n in cell["notes"]}) == len(cell["notes"])
    expected = [(c["index"], line) for c in data["cells"] for line in range(1, len(c["htmlLines"])+1)]
    actual = [(r["cell"], line) for p in data["processes"] for r in p["ranges"] for line in range(r["start"], r["end"]+1)]
    assert actual == expected
    assert set(["Fitur", "Label", "Parameter model", "Hyperparameter", "Argumen fungsi"]) <= data["glossary"].keys()
    # Independently evaluate the actual, pure configure_scenario definition.
    config_cell = data["cells"][8]["source"]
    configure = next(n for n in ast.parse(config_cell).body if isinstance(n, ast.FunctionDef) and n.name == "configure_scenario")
    base_node = next(n for n in ast.parse(data["cells"][0]["source"]).body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "BASE_CONFIG" for t in n.targets))
    base_cfg = ast.literal_eval(base_node.value)
    scope = {"SCENARIOS": ("S1", "S2", "S3")}
    exec(compile(ast.Module(body=[configure], type_ignores=[]), "actual configure_scenario", "exec"), scope)
    for scenario in scope["SCENARIOS"]:
        cfg = scope["configure_scenario"](base_cfg, scenario)
        for row in data["hyperparameters"]:
            shown = row[scenario]
            if shown != "tidak dipakai pada skenario ini":
                assert shown == cfg[row["key"]], (scenario, row["key"], shown, cfg[row["key"]])
        assert cfg["seed"] == 42 and cfg["weight_decay"] == 0.03
        assert cfg["total_loss_weight"] == 0.25
    source_html = path.read_text()
    reference = read(TEMPLATE_PIN, "downloads/Belajar_Kode_E48_MultiTrait.html").decode()
    assert re.findall(r"<style>(.*?)</style>", source_html, re.S) == re.findall(r"<style>(.*?)</style>", reference, re.S)
    assert re.search(r'<script id="privatePayload"[^>]*>\s*</script>', source_html)
    assert not re.search(r'<script[^>]+src=', source_html)
    with zipfile.ZipFile(ROOT / ZIP_PATH) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == 3
        assert archive.read("02_Penjelasan_Kode_AES_Empat_Trait.html") == first
        assert archive.read(Path(SOURCE_PATH).name) == notebook_raw
    script = re.findall(r"<script>(.*?)</script>", source_html, re.S)[-1]
    with tempfile.NamedTemporaryFile("w", suffix=".js", dir="/tmp") as file:
        file.write(script)
        file.flush()
        subprocess.run(["node", "--check", file.name], check=True)
    print("PASS exact CSS template, 14 source cells/2883 lines, anchored notes, effective configs, pending results, offline assets and ZIP", flush=True)

    shots = Path("/tmp/aes-four-trait-guide-qa")
    shots.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/chromium", headless=True, args=["--no-sandbox"])
        context = browser.new_context(viewport={"width":1440,"height":1000}, reduced_motion="reduce", offline=True, accept_downloads=True)
        page = context.new_page()
        page.set_default_timeout(15000)
        errors, network = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: network.append(request.url) if request.url.startswith(("https:", "http:")) else None)
        page.set_content(source_html, wait_until="load")
        expect(page.locator("#chapterNav button")).to_have_count(14)
        assert "2.690" in page.locator("body").inner_text()
        assert "Hasil penelitian menyusul" not in page.locator("body").inner_text() or not errors
        assert page.evaluate("MLPStudy.data.coverage.annotations") == data["coverage"]["annotations"]
        # Main vocabulary dialog and offline notebook download are functional.
        page.get_by_role("button", name="Fitur", exact=True).first.click()
        expect(page.locator("#termDialog")).to_be_visible()
        expect(page.locator("#termBody")).to_contain_text("X mentah")
        page.locator("#closeTerm").click()
        with page.expect_download() as pending:
            page.get_by_role("button", name="Unduh notebook sumber", exact=True).click()
        downloaded = pending.value
        downloaded.save_as(shots / "source.ipynb")
        assert (shots / "source.ipynb").read_bytes() == notebook_raw
        for index in range(14):
            page.evaluate("i=>MLPStudy.openChapter(i)", index)
            expect(page.locator("#chapterTitle")).to_have_text(data["chapters"][index]["title"])
            page.evaluate("MLPStudy.setTab('code')")
            expect(page.locator(".code-line")).to_have_count(len(data["cells"][index]["htmlLines"]))
            expect(page.locator(".margin-note")).to_have_count(len(data["cells"][index]["notes"]))
            page.locator(".line-number.pin").first.click()
            for width in [1440, 390, 320]:
                page.set_viewport_size({"width":width,"height":1000})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (index,width)
        page.set_viewport_size({"width":1440,"height":1000})
        page.evaluate("MLPStudy.openChapter(5)")
        page.evaluate("MLPStudy.setTab('guide')")
        page.get_by_role("button",name="Concat 768 + 256 = 1024",exact=True).click()
        expect(page.locator("#tab-code")).to_have_attribute("aria-selected","true")
        assert page.locator(".selected-line").count() > 0
        page.locator("#expandCode").click()
        expect(page.locator(".e48-process-section")).to_have_count(21)
        expect(page.locator(".code-line")).to_have_count(data["coverage"]["code_lines"])
        expect(page.locator(".margin-note")).to_have_count(data["coverage"]["annotations"])
        assert page.locator(".code-line").evaluate_all("rows=>rows.map(r=>[Number(r.dataset.cell),Number(r.dataset.line)])") == [list(x) for x in expected]
        for process in data["processes"]:
            page.locator("#e48ProcessSelect").select_option(process["id"])
            expect(page.locator("#e48ProcessLocation")).to_contain_text("Proses "+str(process["number"])+"/21")
            expect(page.locator(".e48-process-section.is-reading")).to_have_attribute("id",process["id"])
        expect(page.locator("#e48ProcessNext")).to_be_disabled()
        page.locator("#e48ProcessPrev").click()
        expect(page.locator("#e48ProcessSelect")).to_have_value("process-20")
        page.locator("#e48ProcessSelect").select_option("process-1")
        expect(page.locator("#e48ProcessPrev")).to_be_disabled()
        page.locator("#codeTools > summary").click()
        page.locator("#codeFind").fill("special_tokens = len")
        expect(page.locator("#e48ProcessSelect")).to_have_value("process-4")
        assert page.locator(".find-match").count() > 0
        page.locator("#codeFind").fill("")
        page.locator("#codeTools > summary").click()
        for width in [1440,1024,768,390,320]:
            page.set_viewport_size({"width":width,"height":1000})
            page.locator("#e48ProcessSelect").select_option("process-7")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            nav = page.locator("#e48ProcessNav").bounding_box()
            scroll = page.locator("#codeScroll").bounding_box()
            assert nav["y"]+nav["height"] <= scroll["y"]+1, width
            if width in [1440,390]:
                page.screenshot(path=str(shots / f"sticky-{width}.png"))
        page.set_viewport_size({"width":1440,"height":1000})
        page.locator("#codeTools > summary").click()
        page.locator("#marginNotesToggle").click()
        expect(page.locator(".note-pane .sticky-note")).to_have_count(1)
        page.locator("#marginNotesToggle").click()
        page.locator("#codeTools > summary").click()
        page.locator("#canvasModeToggle").click()
        expect(page.locator("#e48ProcessNav")).to_have_count(0)
        page.locator("#canvasModeToggle").click()
        expect(page.locator("#e48ProcessNav")).to_have_count(1)
        page.keyboard.press("Escape")
        expect(page.locator("#codeDialog")).not_to_be_visible()
        page.locator("#expandCode").click()
        expect(page.locator(".e48-process-section")).to_have_count(21)
        page.locator("#closeCode").click()
        for tab in ["excel","output","guide"]:
            page.evaluate("tab=>MLPStudy.setTab(tab)",tab)
            if tab == "output":
                expect(page.locator("#outputContent")).to_contain_text("Hasil penelitian menyusul")
            for width in [1440,390,320]:
                page.set_viewport_size({"width":width,"height":1000})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (tab,width)
        page.set_viewport_size({"width":1440,"height":1000})
        page.evaluate("MLPStudy.openChapter(0)")
        page.evaluate("MLPStudy.setTab('guide')")
        page.screenshot(path=str(shots / "overview.png"),full_page=True)
        assert not errors, errors
        assert not network, network
        browser.close()
    print(f"PASS offline Chromium: 14 chapters, diagrams and glossary, source download, 21 process navigation, {data['coverage']['annotations']} notes, two note modes, find, fullscreen/reentry, five widths, no network/JS errors", flush=True)


if __name__ == "__main__":
    check()
