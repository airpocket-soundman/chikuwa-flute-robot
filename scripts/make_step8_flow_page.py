"""PC: docs/step8-flow.html, the page that shows which parts of step8 each mode uses.

    python scripts/export_step8_view_onnx.py                      # models/step8p6/onnx/step8_view.onnx
    (open it in Netron, save its drawing as docs/step8-flow/netron_step8_view.svg with the node ids kept)
    python scripts/make_step8_flow_page.py

Every node of the joined graph belongs to a part by its name's prefix (ear/, write/, read/, act/, valve/, cond/,
end/, switch/); a part is used in the modes of PART_MODES.  An edge is used when both its ends are; a graph input
when one of its readers is; a graph output when its writer is.  The page dims the rest, in the Netron drawing
and in the diagram beside it.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import onnx

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODES = ("idle", "listen", "play")
PART_MODES = {"cond": MODES, "switch": MODES, "ear": ("listen", "play"), "write": ("listen",),
              "read": ("play",), "act": ("play",), "valve": ("play",), "end": ("play",)}


def modes_of(model):
    g = model.graph
    node_modes, producer, readers = {}, {}, {}
    for n in g.node:
        m = set(PART_MODES[n.name.split("/")[0]])
        node_modes[n.name] = m
        for o in n.output:
            producer[o] = m
        for i in n.input:
            readers.setdefault(i, set()).update(m)
    ids = {}
    for name, m in node_modes.items():
        ids[f"node-name-{name}"] = m
    for i in g.input:
        ids[f"input-name-{i.name}"] = readers.get(i.name, set())
    for o in g.output:
        ids[f"output-name-{o.name}"] = producer.get(o.name, set())
    for t in set(producer) | set(readers):
        a = producer.get(t, readers.get(t, set()))
        ids[f"edge-{t}"] = a & readers.get(t, a) if t in producer else readers.get(t, set())
    return {k: sorted(v) for k, v in ids.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="models/step8p6/onnx/step8_view.onnx")
    ap.add_argument("--svg", default="docs/step8-flow/netron_step8_view.svg")
    ap.add_argument("--template", default="docs/step8-flow/template.html")
    ap.add_argument("--out", default="docs/step8-flow.html")
    args = ap.parse_args()
    ids = modes_of(onnx.load(ROOT / args.onnx, load_external_data=False))
    svg = (ROOT / args.svg).read_text(encoding="utf-8")
    svg = re.sub(r'\swidth="\d+"\s+height="\d+"', "", svg, count=1)
    page = (ROOT / args.template).read_text(encoding="utf-8")
    page = page.replace("<!--NETRON_SVG-->", svg).replace("/*MODE_MAP*/{}", json.dumps(ids, separators=(",", ":")))
    (ROOT / args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out} ({len(page) / 1e6:.1f} MB, {len(ids)} ids)")


if __name__ == "__main__":
    main()
