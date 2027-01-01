# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import json
import zipfile
from io import BytesIO

import pandas as pd
from embedding_atlas.data_source import DataSource


def test_exports_include_entries_from_other_instances(tmp_path, monkeypatch):
    monkeypatch.setattr("embedding_atlas.cache.user_cache_path", lambda _: tmp_path)
    static = tmp_path / "static"
    static.mkdir()
    df = pd.DataFrame({"x": [1]})
    first = DataSource("shared", df, {})
    second = DataSource("shared", df, {})
    first.cache_set("labels", ["one"])
    second.cache_set("colors", ["red"])
    DataSource("other", df, {}).cache_set("unrelated", [2])

    with zipfile.ZipFile(BytesIO(first.make_archive(str(static)))) as archive:
        assert json.loads(archive.read("data/cache/labels")) == ["one"]
        assert json.loads(archive.read("data/cache/colors")) == ["red"]
        assert "data/cache/unrelated" not in archive.namelist()

    folder = tmp_path / "export"
    second.export_to_folder(str(static), str(folder))
    cache = folder / "data" / "cache"
    assert json.loads((cache / "labels").read_text()) == ["one"]
    assert json.loads((cache / "colors").read_text()) == ["red"]
    assert not (cache / "unrelated").exists()
