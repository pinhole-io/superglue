"""Example 47: an on-call status update.

Set ``OPENAI_API_KEY``. The graph reads three incident notes.
One child graph writes one sentence for each note.
An editor joins those sentences into a status update.

Set ``TYPESAFE_API_KEY`` to judge that update.
A pass publishes it. A failure rewrites it once.
The second judge publishes the rewrite or holds it for a person.

    OPENAI_API_KEY=... uv run examples/47_incident_status.py
"""

import os

import superglue

NOTES = [
    "Checkout error rate rose to 8% at 14:10 UTC. The payments API returned HTTP 504.",
    "The payments API was rolled back to build 481 at 14:27 UTC. The error rate fell to 1%.",
    "Support has 12 open tickets about failed payments. No customer data loss was reported.",
]

LINE_PROMPT = (
    "Write one sentence about this incident note. Use only facts from the note. "
    "Do not invent a root cause, an impact count, or a restoration time.\n{item}"
)
UPDATE_PROMPT = (
    "Write an on-call status update in at most 4 sentences. Use only these notes. "
    "Do not invent a root cause, an impact count, or a restoration time.\n{lines}"
)
REVISE_PROMPT = (
    "Notes:\n{lines}\n\nCurrent update:\n{update}\n\nJudge:\n{grade}\n\n"
    "Rewrite the update in at most 4 sentences. Remove any root cause, impact count, "
    "or restoration time that the notes do not state."
)
PACKET = "Notes:\n{lines}\n\nUpdate:\n{update}"
HOLD = "A person needs to confirm this status update before it is posted."

openai = os.environ.get("OPENAI_API_KEY", "")
typesafe = os.environ.get("TYPESAFE_API_KEY", "")
if not openai:
    print("Set OPENAI_API_KEY to run this example.")
    raise SystemExit(0)

model = os.environ.get("OPENAI_MODEL", "gpt-6-luna")
base_url = os.environ.get("OPENAI_BASE_URL")
if base_url is None:
    base_url = "https://api.openai.com" if openai.startswith("sk-") else "http://localhost:11434"


def scribe():
    return {
        "name": "scribe",
        "persona": "an on-call scribe who states only the facts in front of them",
        "goals": [],
        "instructions": [],
        "constraints": [],
        "model": model,
        "max_tool_rounds": 16,
        "max_output_retries": 3,
        "system_prompt_override": None,
        "reasoning_effort": None,
    }


def note_graph():
    return {
        "name": "note",
        "output": "line",
        "nodes": [
            {
                "id": "line",
                "visits": 1,
                "step": {"kind": "agent", "spec": scribe(), "prompt": LINE_PROMPT},
            }
        ],
    }


def judge_config():
    return {
        "id": "status.grounded",
        "model": "typesafe:jev-latest",
        "timeout_ms": 400,
        "on_error": "error",
        "questions": {
            "grounded": {
                "type": "noul",
                "instructions": (
                    "The update does not add a root cause, an impact count, "
                    "or a restoration time that the notes do not state"
                ),
            }
        },
        "outputs": [
            {
                "kind": "noul",
                "name": "pass",
                "from": "grounded",
                "threshold": 0.5,
                "required": False,
            }
        ],
    }


def summary_spec():
    return {
        "name": "status",
        "require": ["notes"],
        "output": "update",
        "nodes": [
            {
                "id": "lines",
                "visits": 1,
                "step": {"kind": "fanout", "items": "notes", "graph": note_graph()},
            },
            {
                "id": "update",
                "visits": 1,
                "depends": ["lines"],
                "step": {"kind": "agent", "spec": scribe(), "prompt": UPDATE_PROMPT},
            },
        ],
    }


def judged_spec():
    return {
        "name": "status",
        "require": ["notes"],
        "output": "answer",
        "nodes": [
            {
                "id": "lines",
                "visits": 1,
                "step": {"kind": "fanout", "items": "notes", "graph": note_graph()},
            },
            {
                "id": "update",
                "visits": 1,
                "depends": ["lines"],
                "step": {"kind": "agent", "spec": scribe(), "prompt": UPDATE_PROMPT},
            },
            {
                "id": "packet",
                "visits": 1,
                "depends": ["update"],
                "step": {"kind": "map", "template": PACKET},
            },
            {
                "id": "grade",
                "visits": 1,
                "depends": ["packet"],
                "step": {"kind": "judge", "input": "packet", "config": judge_config()},
                "when": [{"path": "pass", "equals": True, "target": "publish"}],
                "otherwise": "revise",
            },
            {
                "id": "publish",
                "write": "answer",
                "visits": 1,
                "step": {"kind": "map", "template": "{update}"},
            },
            {
                "id": "revise",
                "write": "update",
                "visits": 1,
                "step": {"kind": "agent", "spec": scribe(), "prompt": REVISE_PROMPT},
            },
            {
                "id": "packet2",
                "visits": 1,
                "depends": ["revise"],
                "step": {"kind": "map", "template": PACKET},
            },
            {
                "id": "grade2",
                "visits": 1,
                "depends": ["packet2"],
                "step": {"kind": "judge", "input": "packet2", "config": judge_config()},
                "when": [{"path": "pass", "equals": True, "target": "publish"}],
                "otherwise": "hold",
            },
            {
                "id": "hold",
                "write": "answer",
                "visits": 1,
                "step": {"kind": "map", "template": HOLD},
            },
        ],
    }


if typesafe:
    print("The graph summarizes the notes, then judges the update.")
    spec = judged_spec()
    client = superglue.Client(
        api_key=openai,
        model=model,
        base_url=base_url,
        api_keys={"typesafe": typesafe},
    )
else:
    print("TYPESAFE_API_KEY is unset. The graph summarizes the notes.")
    spec = summary_spec()
    client = superglue.Client(api_key=openai, model=model, base_url=base_url)

print("Notes:")
for note in NOTES:
    print("-", note)
print("Running the graph...")
answer = client.run_graph(spec, {"notes": NOTES})
print("Status:", answer)
