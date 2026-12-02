"""The audit graph's Mermaid diagram in docs/architecture.md matches the code.

To redraw it after changing `build_graph()`, replace the block under the
`audit-graph` marker with the output of:

    uv run python -c "from ocr_pipeline.graph.build import build_graph; \
print(build_graph().compile().get_graph().draw_mermaid())"
"""

import re
from pathlib import Path

from ocr_pipeline.graph.build import build_graph

DOC = Path(__file__).parents[1] / "docs" / "architecture.md"
BLOCK = re.compile(
    r"<!-- audit-graph: generated, don't edit by hand -->\n```mermaid\n(.*?)```",
    re.DOTALL,
)


def test_architecture_diagram_matches_the_graph() -> None:
    found = BLOCK.search(DOC.read_text())
    assert found, "no audit-graph Mermaid block in docs/architecture.md"
    drawn = build_graph().compile().get_graph().draw_mermaid()
    assert found.group(1).strip() == drawn.strip(), (
        "docs/architecture.md's audit graph is stale: redraw it (see this"
        " test's docstring)"
    )
