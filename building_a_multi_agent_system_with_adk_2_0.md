# Building a Multi-Agent System with ADK 2.0

*Last updated: December 2026*  
*Format: Google Codelab / Live Workshop Edition (Cloud Shell + Cloud Credits)*

## Step 1: Introduction

### Overview

In this codelab, you will build a distributed, self-correcting **Course Creation System** using **Agent Development Kit (ADK) 2.0** (`google-adk>=2.16.1`), typed Pydantic graph contracts, the **Agent-to-Agent (A2A)** protocol (`a2a-sdk`), and **Google Cloud Run**.

Rather than relying on a single monolithic prompt or shuttling untyped strings through `session.state` callbacks, ADK 2.0 models multi-agent orchestration as an explicit directed graph (`Workflow`):

* **Researcher Node (`researcher`)**: Uses Gemini with built-in `google_search` grounding to gather facts, concepts, and sources.
* **Judge Node (`judge`)**: Audits the research against a strict Pydantic schema (`JudgeFeedback`) and blocks ad-hoc delegation.
* **Content Builder Node (`content_builder`)**: Converts approved `ResearchFindings` into a structured Markdown course module.
* **Orchestrator Workflow (`course_creation_workflow`)**: Connects remote A2A specialist services, pure `@node` / `FunctionNode` adapters, typed `node_input` handoffs, and conditional loop routing (`Event(route=...)`).

### Prerequisites

* Basic Python 3.11–3.13 knowledge (`requires-python = ">=3.11,<3.14"`).
* A Google Cloud project with billing enabled (workshop Cloud credits work well here).
* Comfort running commands in Cloud Shell or a local terminal.

### What you'll do

1. Provision a low-cost Cloud Shell workspace and enable only the APIs needed for Vertex AI and Cloud Run.
2. Define shared Pydantic schemas (`ResearchRequest`, `ResearchFindings`, `JudgeFeedback`) for edge-level data validation.
3. Build and test three isolated ADK 2.0 specialist agents (`researcher`, `judge`, `content_builder`).
4. Wire those agents as remote A2A nodes inside an ADK 2.0 `Workflow` with a deterministic retry loop and optional parallel `JoinNode` fan-out.
5. Run the distributed system locally, deploy it to Cloud Run with scale-to-zero defaults to protect workshop credits, and clean up resources afterward.

### Architecture & Orchestration Principles

In ADK 2.0, `BaseAgent` subclasses `BaseNode`, so local agents, `RemoteA2aAgent` clients, and Python `FunctionNode`s sit on the same graph canvas:

* **Direct `node_input` propagation**: Each node's output flows directly into the next node's `node_input`, automatically validated and coerced into the parameter's Pydantic annotation.
* **Pure routing nodes**: A Python router node inspects `node_input: JudgeFeedback` and returns `Event(route="retry" | "pass", output=..., state={...})`.
* **Stable prompt prefixes**: Invariant rules live in `static_instruction`, keeping the system prefix consistent across retries for implicit prompt caching.

```text
START
  └─▶ prepare_request
        └─▶ researcher (A2A :8001)
              └─▶ capture_findings
                    └─▶ judge (A2A :8002)
                          └─▶ feedback_router
                                ├── route="retry" (iteration < 3) ──▶ researcher
                                └── route="pass"  (or max retries) ─▶ content_builder (A2A :8003)
```

![System Design](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg1.png)

---

## Step 2: Setup

> **Tip (Cloud credits):** Use `gemini-2.5-flash` throughout the lab and deploy Cloud Run services with `--min-instances=0` so idle workshop projects incur minimal charges.

### Open Cloud Shell and clone the starter repository

```bash
cd ~
git clone https://github.com/romanejaquez/adk-lab-starter.git
cd adk-lab-starter
```

### Enable Google Cloud APIs

```bash
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  aiplatform.googleapis.com \
  compute.googleapis.com
```

### Install & upgrade ADK 2.0 dependencies with `uv`

Ensure the project lockfiles are up to date with the latest **ADK 2.0** (`google-adk>=2.16.1`), `a2a-sdk`, `google-genai`, `fastapi`, and `uvicorn` releases across the root project, each agent microservice, and the web app, then sync:

```bash
pip install uv

# Refresh lockfiles to the latest compatible ADK 2.0 releases
uv lock --upgrade
for dir in agents/researcher agents/judge agents/content_builder agents/orchestrator app; do
  uv lock --upgrade --directory "$dir"
done

uv sync
```

### Configure environment variables

```bash
cat << 'EOF' > .env
export GOOGLE_CLOUD_PROJECT=$(gcloud config get-value project)
export GOOGLE_CLOUD_LOCATION=global
export GOOGLE_GENAI_USE_VERTEXAI=true
export MODEL=gemini-2.5-flash
EOF
source .env
```

> If you open a second terminal tab during the workshop, run `source .env` before starting a server.

### Create shared typed contracts (`shared/schemas.py`)

Create `shared/__init__.py` (empty) and `shared/schemas.py` so every agent and workflow edge shares identical Pydantic models:

```python
from typing import Literal
from pydantic import BaseModel, Field

# TODO: Add the Pydantic models ResearchRequest, ResearchFindings and JudgeFeedback

class ResearchRequest(BaseModel):
    topic: str = Field(description="Course topic requested by the learner.")
    revision_feedback: str | None = Field(
        default=None,
        description="Specific critique from the Judge when retrying research.",
    )


class ResearchFindings(BaseModel):
    topic: str
    summary: str
    key_concepts: list[str]
    sources: list[str]


class JudgeFeedback(BaseModel):
    status: Literal["pass", "fail"] = Field(
        description="'pass' if research is thorough and accurate; 'fail' otherwise."
    )
    feedback: str = Field(
        description="Actionable gaps to address on retry, or a short approval note."
    )
```

Because each agent in `adk-lab-starter` runs as an isolated microservice from its own directory (just like `adk_app.py` and `a2a_utils.py`), symlink `shared/schemas.py` into each agent directory:

```bash
for svc in researcher judge content_builder orchestrator; do
  ln -sf ../../shared/schemas.py "agents/${svc}/schemas.py"
done
```

---

## Step 3: The Researcher Agent

![The Researcher Agent](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg2.png)

The Researcher has one job: gather accurate, current facts using Gemini's built-in `google_search` tool and emit structured `ResearchFindings`.

Open `agents/researcher/agent.py` and replace its contents with:

```python
import os
from google.adk.agents import Agent
from google.adk.tools import google_search
from schemas import ResearchRequest

MODEL = os.environ.get("MODEL", "gemini-2.5-flash")

# Note: Vertex AI does not allow combining `tools=[google_search]` with
# `output_schema` (controlled generation) on Gemini 2.5 Flash. Instead, we
# instruct the researcher to return JSON matching ResearchFindings, which the
# orchestrator's `capture_findings` node validates against the Pydantic schema.
researcher = Agent(
    name="researcher",
    model=MODEL,
    description="Gathers grounded topic research using Google Search.",
    static_instruction=(
        "You are an expert technical researcher. Use `google_search` to gather "
        "accurate, current facts, core concepts, and authoritative sources. "
        "If `revision_feedback` is present, target those exact gaps.\n\n"
        "Respond ONLY with a valid JSON object matching this exact structure:\n"
        '{\n'
        '  "topic": "string",\n'
        '  "summary": "string",\n'
        '  "key_concepts": ["string"],\n'
        '  "sources": ["string"]\n'
        "}"
    ),
    input_schema=ResearchRequest,
    tools=[google_search],
)

root_agent = researcher
```

### Key Concept: Grounded Search + Edge-Level Schema Validation

Vertex AI disallows combining `tools=[google_search]` with `output_schema` (controlled generation) in the same Gemini 2.5 Flash request. By keeping `researcher` focused on `input_schema=ResearchRequest` + `tools=[google_search]` and validating its JSON output at the orchestrator's `capture_findings` edge against `ResearchFindings`, you keep both live Google Search grounding and strict Pydantic contracts.

---

## Step 4: The Judge Agent

![The Judge Agent](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg3.png)

The Judge acts as a deterministic quality gate in the workflow graph. It accepts `ResearchFindings` and returns `JudgeFeedback`.

Open `agents/judge/agent.py` and replace its contents with:

```python
import os
from google.adk.agents import Agent
from schemas import JudgeFeedback, ResearchFindings

MODEL = os.environ.get("MODEL", "gemini-2.5-flash")

judge = Agent(
    name="judge",
    model=MODEL,
    description="Audits research completeness and returns a structured verdict.",
    static_instruction=(
        "You are a strict technical editor. Evaluate the incoming "
        "`ResearchFindings` for completeness, accuracy, and source quality. "
        "Return status='fail' with concrete gaps if anything essential is missing; "
        "otherwise return status='pass'."
    ),
    input_schema=ResearchFindings,
    output_schema=JudgeFeedback,
    disallow_transfer_to_parent=True,
    disallow_transfer_to_peers=True,
)

root_agent = judge
```

### Key Concept: Locking Down Gate Nodes

Setting `disallow_transfer_to_parent=True` and `disallow_transfer_to_peers=True` prevents the Judge from bypassing the graph edge or starting a side conversation with the user.

---

## Step 5: Testing in Isolation

Before wiring A2A networking, verify both specialist nodes individually with `adk run`.

### Test the Researcher

```bash
uv run adk run agents/researcher
```

Send a JSON payload matching `ResearchRequest`:

```json
{"topic": "Population of Tokyo in 2020"}
```

Confirm that it invokes `google_search` and returns JSON with `topic`, `summary`, `key_concepts`, and `sources`. Exit with `Ctrl+C`.

### Test the Judge

```bash
uv run adk run agents/judge
```

Send intentionally thin `ResearchFindings`:

```json
{"topic": "Tokyo", "summary": "Tokyo is a city.", "key_concepts": [], "sources": []}
```

Confirm it returns `{"status": "fail", "feedback": "..."}`. Exit with `Ctrl+C`.

---

## Step 6: The Content Builder Agent

![The Content Builder Agent](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg4.png)

Once the Judge approves the findings (or `MAX_ITERATIONS` is reached), `content_builder` formats the approved `ResearchFindings` into a readable course module.

Open `agents/content_builder/agent.py` and replace its contents with:

```python
import os
from google.adk.agents import Agent
from schemas import ResearchFindings

MODEL = os.environ.get("MODEL", "gemini-2.5-flash")

content_builder = Agent(
    name="content_builder",
    model=MODEL,
    description="Transforms approved research into a structured course module.",
    static_instruction=(
        "You are an expert course author. Turn the approved `ResearchFindings` "
        "into a clear Markdown module:\n"
        "1. Start with one `#` (H1) title.\n"
        "2. Use `##` (H2) for main section headings.\n"
        "3. Use concise bullet points, concrete examples, and a Sources section."
    ),
    input_schema=ResearchFindings,
)

root_agent = content_builder
```

### Key Concept: Explicit Edge Handoffs Over Hidden State

Because `content_builder` declares `input_schema=ResearchFindings`, the orchestrator does not need an `after_agent_callback` writing magic string keys into `session.state`. The incoming edge supplies the validated payload directly.

---

## Step 7: The Orchestrator (Remote A2A Nodes)

![The Orchestrator](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg5.png)

Each specialist runs as its own A2A HTTP microservice so teams can scale, version, and redeploy agents independently. In ADK 2.0, `RemoteA2aAgent` connects to each service's well-known agent card (`AGENT_CARD_WELL_KNOWN_PATH`).

Open `agents/orchestrator/agent.py` and replace its contents with the imports and explicit `RemoteA2aAgent` definitions for each specialist service:

```python
import json
import os
import re
from typing import Any, TypeVar

from google.adk.agents.context import Context
from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.apps import App
from google.adk.events import Event
from google.adk.workflow import FunctionNode, JoinNode, RetryConfig, START, Workflow, node
from google.genai import types
from pydantic import BaseModel

from authenticated_httpx import create_authenticated_client
from schemas import JudgeFeedback, ResearchFindings, ResearchRequest

MAX_ITERATIONS = 3
T = TypeVar("T", bound=BaseModel)

# --- Remote A2A Agents ---


def forward_latest_payload(
    ctx: Any,
    _agent_name: str,
    part_converter: Any,
) -> tuple[list[Any], str | None]:
    """Forwards only the preceding node's JSON payload over A2A (no history wrapper)."""
    for event in reversed(ctx.session.events):
        if event.content and event.content.parts:
            parts = []
            for part in event.content.parts:
                converted = part_converter(part)
                if isinstance(converted, list):
                    parts.extend(converted)
                elif converted is not None:
                    parts.append(converted)
            if parts:
                return parts, None
    return [], None


researcher_url = os.environ.get(
    "RESEARCHER_AGENT_CARD_URL",
    f"http://localhost:8001/a2a/agent{AGENT_CARD_WELL_KNOWN_PATH}",
)
researcher = RemoteA2aAgent(
    name="researcher",
    description="Remote A2A researcher backed by Google Search.",
    agent_card=researcher_url,
    httpx_client=create_authenticated_client(researcher_url),
    context_builder=forward_latest_payload,
)

judge_url = os.environ.get(
    "JUDGE_AGENT_CARD_URL",
    f"http://localhost:8002/a2a/agent{AGENT_CARD_WELL_KNOWN_PATH}",
)
judge = RemoteA2aAgent(
    name="judge",
    description="Remote A2A quality gate returning JudgeFeedback.",
    agent_card=judge_url,
    httpx_client=create_authenticated_client(judge_url),
    context_builder=forward_latest_payload,
)

content_builder_url = os.environ.get(
    "CONTENT_BUILDER_AGENT_CARD_URL",
    f"http://localhost:8003/a2a/agent{AGENT_CARD_WELL_KNOWN_PATH}",
)
content_builder = RemoteA2aAgent(
    name="content_builder",
    description="Remote A2A course module generator.",
    agent_card=content_builder_url,
    httpx_client=create_authenticated_client(content_builder_url),
    context_builder=forward_latest_payload,
)
```

---

## Step 8: The Feedback Router (`@node` and `FunctionNode`)

Append the adapter nodes (`prepare_request`, `capture_findings`) and the deterministic `feedback_router` (wrapped in `FunctionNode` with `RetryConfig`) to `agents/orchestrator/agent.py`:

```python
def _extract_text(raw: Any) -> str:
    if isinstance(raw, types.Content):
        return "".join(part.text for part in (raw.parts or []) if part.text).strip()
    if isinstance(raw, str):
        return raw.strip()
    return str(raw).strip()


def _parse_model(raw: Any, model_cls: type[T]) -> T:
    if isinstance(raw, model_cls):
        return raw
    if isinstance(raw, dict):
        return model_cls.model_validate(raw)
    text = _extract_text(raw)
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    return model_cls.model_validate_json(fenced)


def _json_content(payload: dict) -> types.Content:
    """Wraps a JSON payload in Content so RemoteA2aAgent forwards it over A2A."""
    return types.Content(role="user", parts=[types.Part(text=json.dumps(payload))])


def _resolve_agent_output(ctx: Context, node_input: Any, author: str) -> Any:
    """Returns node_input, or falls back to the remote agent's latest session event."""
    if node_input is not None:
        return node_input
    for event in reversed(ctx.session.events):
        if event.author != author:
            continue
        if event.error_message:
            raise RuntimeError(f"Remote agent '{author}' failed: {event.error_message}")
        if event.content and event.content.parts:
            text = _extract_text(event.content)
            if text:
                return text
    raise RuntimeError(f"Remote agent '{author}' returned no output.")


@node(name="prepare_request")
def prepare_request(node_input: Any) -> Event:
    """Converts initial user Content from START into a typed ResearchRequest."""
    topic = _extract_text(node_input)
    payload = ResearchRequest(topic=topic).model_dump()
    return Event(
        content=_json_content(payload),
        output=payload,
        state={"topic": topic, "iteration": 0},
    )


@node(name="capture_findings")
def capture_findings(ctx: Context, node_input: Any) -> Event:
    """Forwards typed findings to Judge while checkpointing the latest copy."""
    raw = _resolve_agent_output(ctx, node_input, "researcher")
    findings = _parse_model(raw, ResearchFindings)
    payload = findings.model_dump()
    return Event(
        content=_json_content(payload),
        output=payload,
        state={"latest_findings": payload},
    )


def _route_judge(
    ctx: Context,
    node_input: Any,
    topic: str,
    iteration: int,
    latest_findings: dict,
) -> Event:
    """Inspects JudgeFeedback and decides whether to retry research or proceed to content building."""
    # 1. Read and validate the Judge's structured verdict (status: "pass" | "fail", feedback: str)
    raw = _resolve_agent_output(ctx, node_input, "judge")
    verdict = _parse_model(raw, JudgeFeedback)
    next_iteration = iteration + 1

    # 2. Exit the loop if the Judge approved the research OR we hit the retry cap
    if verdict.status == "pass" or next_iteration >= MAX_ITERATIONS:
        return Event(
            route="pass",  # Matches the "pass": content_builder edge in Workflow
            content=_json_content(latest_findings),
            output=latest_findings,
            state={"iteration": next_iteration},
        )

    # 3. Otherwise, package the Judge's critique into a new ResearchRequest and loop back
    retry_payload = ResearchRequest(
        topic=topic,
        revision_feedback=verdict.feedback,
    ).model_dump()
    return Event(
        route="retry",  # Matches the "retry": researcher edge in Workflow
        content=_json_content(retry_payload),
        output=retry_payload,
        state={"iteration": next_iteration},
    )


# Wrap _route_judge in FunctionNode so we can attach a RetryConfig directly to the router node
feedback_router = FunctionNode(
    func=_route_judge,
    name="feedback_router",
    retry_config=RetryConfig(max_attempts=2),
)
```

### How `_route_judge` Works

`_route_judge` is a **pure Python router** (zero LLM tokens) that controls the `researcher` ↔ `judge` refinement loop:

1. **Parameter injection**: ADK 2.0 automatically passes the workflow `ctx: Context`, the Judge's output as `node_input`, and the state keys saved by earlier nodes (`topic`, `iteration`, and `latest_findings`).
2. **Verdict validation**: `_parse_model` validates the Judge's response against `JudgeFeedback` so routing decisions are type-safe.
3. **Deterministic branching via `Event(route=...)`**:
   * **`route="pass"`**: Triggered when `verdict.status == "pass"` or `next_iteration >= MAX_ITERATIONS` (preventing infinite loops). It forwards the checkpointed `latest_findings` to `content_builder`.
   * **`route="retry"`**: Triggered when the Judge finds gaps. It constructs a new `ResearchRequest` carrying `revision_feedback=verdict.feedback` and routes back to `researcher`.
4. **`FunctionNode` with `RetryConfig`**: Wrapping `_route_judge` in `FunctionNode` (instead of `@node`) lets you attach `RetryConfig(max_attempts=2)` so transient parsing or state glitches retry automatically.

### Key Concept: Automatic Parameter Injection

ADK 2.0 binds `ctx` to the workflow `Context`, converts the predecessor's output into `node_input: JudgeFeedback`, and resolves `topic`, `iteration`, and `latest_findings` directly from workflow state.

---

## Step 9: The Orchestration Workflow

![The Orchestration Workflow](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg6.png)

Append the `Workflow` graph and `App` entry point to `agents/orchestrator/agent.py`:

```python
course_workflow = Workflow(
    name="course_creation_workflow",
    description="Distributed A2A graph workflow with a self-correcting research loop.",
    edges=[
        (START, prepare_request, researcher, capture_findings, judge, feedback_router),
        (
            feedback_router,
            {
                "retry": researcher,
                "pass": content_builder,
            },
        ),
    ],
)

root_agent = course_workflow
app = App(name="orchestrator", root_agent=root_agent)
```

---

## Optional Step: Parallel Fan-Out with `JoinNode`

> **Note:** This step is optional. Skip ahead to **Step 10: Run Locally** if you are short on time.

For workshops with extra time, you can split research into two concurrent A2A services (`concepts_researcher` and `examples_researcher`) and synchronize them with `JoinNode`:

```python
research_join = JoinNode(name="research_join")


@node(name="merge_research")
def merge_research(node_input: dict, topic: str) -> Event:
    concepts = node_input["concepts_researcher"]
    examples = node_input["examples_researcher"]
    merged = ResearchFindings(
        topic=topic,
        summary=f"{concepts['summary']}\n\n{examples['summary']}",
        key_concepts=concepts["key_concepts"] + examples["key_concepts"],
        sources=list(dict.fromkeys(concepts["sources"] + examples["sources"])),
    )
    payload = merged.model_dump()
    return Event(output=payload, state={"latest_findings": payload})


parallel_workflow = Workflow(
    name="parallel_course_workflow",
    edges=[
        (START, prepare_request, (concepts_researcher, examples_researcher)),
        ((concepts_researcher, examples_researcher), research_join),
        (research_join, merge_research, judge, feedback_router),
        (
            feedback_router,
            {
                "retry": (concepts_researcher, examples_researcher),
                "pass": content_builder,
            },
        ),
    ],
)
```

---

## Step 10: Run Locally

![Run Locally](https://raw.githubusercontent.com/romanejaquez/codelab-assets/refs/heads/main/adkimg7.png)

Launch all three A2A specialist servers (`8001`–`8003`), the orchestrator (`8004`), and the Course Creator web app (`8000`) using the starter script:

```bash
source .env
./run_local.sh
```

Open **http://localhost:8000** in your browser and submit a topic such as:

```text
How HTTP/3 improves mobile latency
```

> **Tip (ADK Dev UI):** If you want to inspect the step-by-step graph execution trace directly in the ADK Dev UI while the specialist A2A servers (`8001`–`8003`) are running, open another terminal and run `uv run adk web agents --port 8005`, then select `orchestrator`.

Inspect the execution trace to verify:

1. `prepare_request` emits a `ResearchRequest`.
2. `researcher` returns grounded `ResearchFindings`.
3. `judge` returns `JudgeFeedback`, triggering `"retry"` if gaps exist or `"pass"` immediately when complete.
4. `content_builder` outputs the final Markdown module.

---

## Step 11: Deploy to Cloud Run

The starter repository includes `./deploy.sh`, which deploys each microservice from its own directory (`agents/researcher`, `agents/judge`, `agents/content_builder`, `agents/orchestrator`, and `app`) with authenticated service-to-service URLs (`*_AGENT_CARD_URL`):

```bash
./deploy.sh
```

Or deploy manually with explicit scale-to-zero workshop limits (`--min-instances=0`, `--max-instances=2`):

```bash
export REGION=us-central1

for svc in researcher judge content_builder; do
  gcloud run deploy "course-${svc//_/-}" \
    --source "agents/${svc}" \
    --region "$REGION" \
    --no-allow-unauthenticated \
    --min-instances=0 \
    --max-instances=2 \
    --set-env-vars="GOOGLE_CLOUD_PROJECT=${GOOGLE_CLOUD_PROJECT},GOOGLE_CLOUD_LOCATION=${GOOGLE_CLOUD_LOCATION},GOOGLE_GENAI_USE_VERTEXAI=true,MODEL=${MODEL}"
done

RESEARCHER_URL=$(gcloud run services describe course-researcher --region "$REGION" --format='value(status.url)')
JUDGE_URL=$(gcloud run services describe course-judge --region "$REGION" --format='value(status.url)')
BUILDER_URL=$(gcloud run services describe course-content-builder --region "$REGION" --format='value(status.url)')

gcloud run deploy course-orchestrator \
  --source agents/orchestrator \
  --region "$REGION" \
  --no-allow-unauthenticated \
  --min-instances=0 \
  --max-instances=2 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${GOOGLE_CLOUD_PROJECT},GOOGLE_CLOUD_LOCATION=${GOOGLE_CLOUD_LOCATION},GOOGLE_GENAI_USE_VERTEXAI=true,MODEL=${MODEL},RESEARCHER_AGENT_CARD_URL=${RESEARCHER_URL}/a2a/agent/.well-known/agent-card.json,JUDGE_AGENT_CARD_URL=${JUDGE_URL}/a2a/agent/.well-known/agent-card.json,CONTENT_BUILDER_AGENT_CARD_URL=${BUILDER_URL}/a2a/agent/.well-known/agent-card.json"

ORCHESTRATOR_URL=$(gcloud run services describe course-orchestrator --region "$REGION" --format='value(status.url)')

gcloud run deploy course-creator \
  --source app \
  --region "$REGION" \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances=2 \
  --set-env-vars="AGENT_SERVER_URL=${ORCHESTRATOR_URL},GOOGLE_CLOUD_PROJECT=${GOOGLE_CLOUD_PROJECT}"
```

> **Production hardening note:** The specialist services and orchestrator are already deployed with `--no-allow-unauthenticated` and authenticated service-to-service requests via `create_authenticated_client`. Ensure the orchestrator's and web app's service accounts have `roles/run.invoker` on their downstream services, and remove `--allow-unauthenticated` from `course-creator` if the UI should be private.

---

## Step 12: Summary & Cleanup / What you built

* Typed Pydantic contracts (`ResearchRequest`, `ResearchFindings`, `JudgeFeedback`) validated across graph edges.
* Isolated ADK 2.0 specialist agents using `static_instruction`, `input_schema`, `output_schema`, and transfer restrictions.
* A distributed A2A `Workflow` graph with `@node` adapters, `FunctionNode` retry configuration, deterministic `Event(route=...)` branching, and an optional parallel `JoinNode` fan-out.
* Scale-to-zero Cloud Run deployments tailored for hands-on workshops using Cloud credits.

### Clean up workshop resources

```bash
for svc in course-researcher course-judge course-content-builder course-orchestrator course-creator; do
  gcloud run services delete "$svc" --region "$REGION" --quiet
done
```

*(If you deployed using `./deploy.sh`, delete `researcher`, `judge`, `content-builder`, `orchestrator`, and `course-creator` instead.)*