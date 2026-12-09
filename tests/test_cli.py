import json

from nueoro.cli import main


def test_cli_roundtrip(tmp_path, fixtures, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.chdir(tmp_path)
    assert main(["ingest", str(fixtures / "chapter.docx")]) == 0
    doc_id = json.loads(capsys.readouterr().out)["id"]
    assert main(["adapt", doc_id, "--provider", "fake"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"
    out = tmp_path / "r.html"
    assert main(["render", doc_id, "--preset", "autism,adhd", "-o", str(out)]) == 0
    html = out.read_text()
    assert "<style>" in html and "Natural selection" in html and "f-focus" in html
    assert main(["list"]) == 0 and doc_id in capsys.readouterr().out
    assert main(["delete", doc_id]) == 0
    assert main(["ingest", str(fixtures / "notes.txt")]) == 2
