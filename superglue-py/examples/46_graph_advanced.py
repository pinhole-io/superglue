"""Example 46: advanced graph shapes.

The steps are map templates. This example needs no API key.
It joins an exclusive branch, leaves a loop, stops at a visit cap,
starts two targets from one route, runs a child graph, and fans out an array.

    uv run examples/46_graph_advanced.py
"""

import superglue

client = superglue.Client(api_key="test", base_url="http://127.0.0.1:9")


def run(spec, payload):
    return client.run_graph(spec, payload)


join = run(
    {
        "name": "join",
        "require": ["flag"],
        "output": "join",
        "nodes": [
            {
                "id": "read",
                "step": {"kind": "map", "template": "{flag}"},
                "when": [{"path": "", "equals": "yes", "target": "yes"}],
                "otherwise": "no",
            },
            {"id": "yes", "step": {"kind": "map", "template": "taken"}},
            {"id": "no", "step": {"kind": "map", "template": "other"}},
            {
                "id": "join",
                "depends": ["yes", "no"],
                "step": {"kind": "map", "template": "{yes}"},
            },
        ],
    },
    {"flag": "yes"},
)
assert join == "taken"
print("join:", join)

leave = run(
    {
        "name": "leave",
        "require": ["n"],
        "output": "stop",
        "nodes": [
            {
                "id": "start",
                "step": {"kind": "map", "template": "{n}"},
                "when": [{"path": "", "equals": "0", "target": "tick"}],
            },
            {
                "id": "tick",
                "visits": 3,
                "step": {"kind": "map", "template": "{n}"},
                "when": [{"path": "", "equals": "1", "target": "tick"}],
                "otherwise": "stop",
            },
            {"id": "stop", "step": {"kind": "map", "template": "done"}},
        ],
    },
    {"n": "0"},
)
assert leave == "done"
print("leave:", leave)

cap = run(
    {
        "name": "cap",
        "output": "tick",
        "nodes": [
            {
                "id": "start",
                "step": {"kind": "map", "template": "go"},
                "when": [{"path": "", "equals": "go", "target": "tick"}],
            },
            {
                "id": "tick",
                "visits": 3,
                "step": {"kind": "map", "template": "again"},
                "when": [{"path": "", "equals": "again", "target": "tick"}],
            },
        ],
    },
    {},
)
assert cap == "again"
print("cap:", cap)

both = run(
    {
        "name": "both",
        "output": "pair",
        "nodes": [
            {
                "id": "gate",
                "step": {"kind": "map", "template": "go"},
                "when": [{"path": "", "equals": "go", "targets": ["left", "right"]}],
            },
            {"id": "left", "step": {"kind": "map", "template": "L"}},
            {"id": "right", "step": {"kind": "map", "template": "R"}},
            {
                "id": "pair",
                "depends": ["left", "right"],
                "step": {"kind": "map", "template": "{left}{right}"},
            },
        ],
    },
    {},
)
assert both == "LR"
print("both:", both)

child = run(
    {
        "name": "outer",
        "require": ["name"],
        "output": "box",
        "nodes": [
            {
                "id": "box",
                "step": {
                    "kind": "subgraph",
                    "graph": {
                        "name": "inner",
                        "require": ["name"],
                        "output": "label",
                        "nodes": [
                            {
                                "id": "label",
                                "step": {"kind": "map", "template": "child {name}"},
                            }
                        ],
                    },
                },
            }
        ],
    },
    {"name": "ada"},
)
assert child == "child ada"
print("child:", child)

spread = run(
    {
        "name": "spread",
        "require": ["rows"],
        "output": "each",
        "nodes": [
            {
                "id": "each",
                "step": {
                    "kind": "fanout",
                    "items": "rows",
                    "graph": {
                        "name": "item",
                        "output": "line",
                        "nodes": [
                            {
                                "id": "line",
                                "step": {"kind": "map", "template": "{index}:{item}"},
                            }
                        ],
                    },
                },
            }
        ],
    },
    {"rows": ["a", "b", "c"]},
)
assert spread == ["0:a", "1:b", "2:c"]
print("spread:", spread)
