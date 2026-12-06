/**
 * Example 47: an on-call status update.
 *
 * Set OPENAI_API_KEY. The graph reads three incident notes.
 * One child graph writes one sentence for each note.
 * An editor joins those sentences into a status update.
 *
 * Set TYPESAFE_API_KEY to judge that update.
 * A pass publishes it. A failure rewrites it once.
 * The second judge publishes the rewrite or holds it for a person.
 *
 *   OPENAI_API_KEY=... node examples/47_incident_status.mjs
 */
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { createClient } = require("../dist/facade.js");

const NOTES = [
  "Checkout error rate rose to 8% at 14:10 UTC. The payments API returned HTTP 504.",
  "The payments API was rolled back to build 481 at 14:27 UTC. The error rate fell to 1%.",
  "Support has 12 open tickets about failed payments. No customer data loss was reported.",
];

const LINE_PROMPT =
  "Write one sentence about this incident note. Use only facts from the note. Do not invent a root cause, an impact count, or a restoration time.\n{item}";
const UPDATE_PROMPT =
  "Write an on-call status update in at most 4 sentences. Use only these notes. Do not invent a root cause, an impact count, or a restoration time.\n{lines}";
const REVISE_PROMPT =
  "Notes:\n{lines}\n\nCurrent update:\n{update}\n\nJudge:\n{grade}\n\nRewrite the update in at most 4 sentences. Remove any root cause, impact count, or restoration time that the notes do not state.";
const PACKET = "Notes:\n{lines}\n\nUpdate:\n{update}";
const HOLD = "A person needs to confirm this status update before it is posted.";

const openai = process.env.OPENAI_API_KEY ?? "";
const typesafe = process.env.TYPESAFE_API_KEY ?? "";
if (!openai) {
  console.log("Set OPENAI_API_KEY to run this example.");
  process.exit(0);
}

const model = process.env.OPENAI_MODEL ?? "gpt-6-luna";
const baseUrl =
  process.env.OPENAI_BASE_URL ??
  (openai.startsWith("sk-") ? "https://api.openai.com" : "http://localhost:11434");

function scribe() {
  return {
    name: "scribe",
    persona: "an on-call scribe who states only the facts in front of them",
    goals: [],
    instructions: [],
    constraints: [],
    model,
    max_tool_rounds: 16,
    max_output_retries: 3,
    system_prompt_override: null,
    reasoning_effort: null,
  };
}

function noteGraph() {
  return {
    name: "note",
    output: "line",
    nodes: [
      {
        id: "line",
        visits: 1,
        step: { kind: "agent", spec: scribe(), prompt: LINE_PROMPT },
      },
    ],
  };
}

function judgeConfig() {
  return {
    id: "status.grounded",
    model: "typesafe:jev-latest",
    timeout_ms: 400,
    on_error: "error",
    questions: {
      grounded: {
        type: "noul",
        instructions:
          "The update does not add a root cause, an impact count, or a restoration time that the notes do not state",
      },
    },
    outputs: [
      {
        kind: "noul",
        name: "pass",
        from: "grounded",
        threshold: 0.5,
        required: false,
      },
    ],
  };
}

function summarySpec() {
  return {
    name: "status",
    require: ["notes"],
    output: "update",
    nodes: [
      {
        id: "lines",
        visits: 1,
        step: { kind: "fanout", items: "notes", graph: noteGraph() },
      },
      {
        id: "update",
        visits: 1,
        depends: ["lines"],
        step: { kind: "agent", spec: scribe(), prompt: UPDATE_PROMPT },
      },
    ],
  };
}

function judgedSpec() {
  return {
    name: "status",
    require: ["notes"],
    output: "answer",
    nodes: [
      {
        id: "lines",
        visits: 1,
        step: { kind: "fanout", items: "notes", graph: noteGraph() },
      },
      {
        id: "update",
        visits: 1,
        depends: ["lines"],
        step: { kind: "agent", spec: scribe(), prompt: UPDATE_PROMPT },
      },
      {
        id: "packet",
        visits: 1,
        depends: ["update"],
        step: { kind: "map", template: PACKET },
      },
      {
        id: "grade",
        visits: 1,
        depends: ["packet"],
        step: { kind: "judge", input: "packet", config: judgeConfig() },
        when: [{ path: "pass", equals: true, target: "publish" }],
        otherwise: "revise",
      },
      {
        id: "publish",
        write: "answer",
        visits: 1,
        step: { kind: "map", template: "{update}" },
      },
      {
        id: "revise",
        write: "update",
        visits: 1,
        step: { kind: "agent", spec: scribe(), prompt: REVISE_PROMPT },
      },
      {
        id: "packet2",
        visits: 1,
        depends: ["revise"],
        step: { kind: "map", template: PACKET },
      },
      {
        id: "grade2",
        visits: 1,
        depends: ["packet2"],
        step: { kind: "judge", input: "packet2", config: judgeConfig() },
        when: [{ path: "pass", equals: true, target: "publish" }],
        otherwise: "hold",
      },
      {
        id: "hold",
        write: "answer",
        visits: 1,
        step: { kind: "map", template: HOLD },
      },
    ],
  };
}

const client = createClient({
  apiKey: openai,
  model,
  baseUrl,
  apiKeys: typesafe ? { typesafe } : undefined,
});

if (typeof client.runGraph !== "function") {
  console.error("Client.runGraph is missing. Rebuild superglue-js from the current source.");
  process.exit(1);
}

const spec = typesafe ? judgedSpec() : summarySpec();
console.log(
  typesafe
    ? "The graph summarizes the notes, then judges the update."
    : "TYPESAFE_API_KEY is unset. The graph summarizes the notes.",
);
console.log("Notes:");
for (const note of NOTES) {
  console.log(`- ${note}`);
}
console.log("Running the graph...");
const answer = await client.runGraph(spec, { notes: NOTES });
console.log("Status:", answer);
