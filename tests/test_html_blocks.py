import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_eval"))

import pytest

from html_blocks import read_json_block

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spine-ai-report.html")


def test_read_json_block_returns_prompts():
    prompts = read_json_block(PAGE, "pipeline-prompts")
    assert prompts["version"] == "1"
    assert set(prompts["stage1"]) == {"system", "user", "schema"}
    assert set(prompts["stage2"]) == {"system", "user", "schema"}
    assert prompts["stage1"]["schema"]["additionalProperties"] is False
    assert prompts["maskDefaults"][0] == {"x0": 0, "y0": 0, "x1": 0.30, "y1": 0.06}
    assert prompts["effort"] == {"stage1": "xhigh", "stage2": "high"}  # R12


def test_read_json_block_raises_when_id_missing(tmp_path):
    page = tmp_path / "p.html"
    page.write_text('<script id="other" type="application/json">{}</script>', encoding="utf-8")
    with pytest.raises(KeyError):
        read_json_block(str(page), "pipeline-prompts")


def test_read_json_block_ignores_similar_ids(tmp_path):
    page = tmp_path / "p.html"
    page.write_text(
        '<script id="pipeline-prompts-old" type="application/json">{"v": 0}</script>\n'
        '<script type="application/json" id="pipeline-prompts">{"v": "\u8594"}</script>',
        encoding="utf-8",
    )
    assert read_json_block(str(page), "pipeline-prompts") == {"v": "\u8594"}
