"""Read JSON script blocks (e.g. pipeline-prompts) from an HTML page.

spine-ai-report.html keeps the two-stage prompts and schemas in
<script id="pipeline-prompts" type="application/json">; the Python evaluator
reads the same block so the browser and the evaluation never drift apart.
"""
import json
import re

_SCRIPT = re.compile(r"<script(\s[^>]*)?>(.*?)</script>", re.IGNORECASE | re.DOTALL)


def read_json_block(html_path, block_id):
    """Return the parsed JSON inside <script id=block_id>; KeyError if absent."""
    with open(html_path, encoding="utf-8") as f:
        html = f.read()
    id_attr = re.compile(r"\bid\s*=\s*[\"']" + re.escape(block_id) + r"[\"']")
    for m in _SCRIPT.finditer(html):
        if id_attr.search(m.group(1) or ""):
            return json.loads(m.group(2))
    raise KeyError(f'no <script id="{block_id}"> in {html_path}')
