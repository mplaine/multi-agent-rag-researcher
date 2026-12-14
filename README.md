# Multi-Agent RAG Researcher

![cover](rag-researcher.png)

Multi-Agent RAG Researcher is based on an orchestrator that coordinates three worker agents to work together on a topic and generate grounded content. It works with two evidence sources: local PDF documents and the web.

The three worker agents are:

-   Retriever Agent: retrieves information from local documents (PDFs), the web, or both.
-   Writer Agent: writes the response based on the retrieved evidence.
-   Verifier Agent: checks the draft written by the Writer Agent and returns the final verified response.

## Key Components

1. `gpt-6-luna` model used by all worker agents (set in `src/rag_researcher/config.py`). You can use a model from another provider. See [Use another model provider](#use-another-model-provider).
2. Jev, the System One model of [TypeSafe](https://typesafe.ai), which selects the route of each user turn
3. LangChain `create_agent` agents for the workers. The orchestrator runs the workers from plain code.
4. Qdrant vector database for local PDF retrieval
5. Tavily for web search
6. SQLite for short-term memory
7. Gradio UI for browser-based interaction
7. Langfuse to trace the agents and the model calls (optional)

## Multi-Agent Architecture

### Data Sources

1. Qdrant Vector Database

Information retrieval from PDFs is handled in the following stages:

-   Multiple PDFs can be loaded from the `docs/` folder or uploaded through the UI.
-   Documents are split into chunks, converted into embeddings, and stored in a local Qdrant collection.
-   Similarity search is then used to retrieve the most relevant chunks across the indexed documents.
-   The retrieved chunks include citation metadata such as document name and page number.

2. Tavily Web Search

Tavily is used to retrieve up-to-date or external information from the web. The retriever can use it when:

-   the indexed PDFs do not cover the query
-   document evidence is weak or incomplete
-   newer information is needed

### Worker Agents

1. Retriever Agent

The role is:

-   It uses two tools: PDF document retrieval and web search.
-   Given a query, it decides whether to use local documents, web search, or both.
-   If local document evidence is missing or weak, it can fall back to web search to gather broader or more up-to-date context.

2. Writer Agent

The role is:

-   It receives the retrieved information from the Retriever Agent.
-   It writes a grounded draft based on the available evidence.
-   It includes supporting citations from PDFs or web sources when they are available.

3. Verifier Agent

The role is:

-   It receives the draft from the Writer Agent together with the evidence.
-   It checks whether the claims in the draft are supported by the retrieved evidence.
-   It returns the final verified response.

### Memory

SQLite is used to provide short-term memory for the multi-agent workflow. For a given session ID, the system stores:

-   the latest user query
-   the latest retrieved evidence for that session

This allows the orchestrator to reuse relevant evidence for follow-up questions instead of retrieving the same information again every time.

### Orchestrator

The orchestrator coordinates the three worker agents: Retriever, Writer, and Verifier.

#### Working Mechanism

-   The router in `src/rag_researcher/router.py` asks Jev yes/no questions about the user query. The code turns the answers into one of four routes.
-   Small talk gets a fixed short reply. A request that is not research gets the fixed refusal.
-   For a research query, the router checks whether the cached evidence of the current session answers the query.
-   If the cached evidence does not answer it, the orchestrator calls the Retriever Agent to gather evidence from PDFs, the web, or both.
-   If there is document evidence but the evidence is weak, the Retriever Agent can also fetch up-to-date information from the web to supplement the local document information.
-   The orchestrator then passes the active evidence and the user query to the Writer Agent so it can generate a grounded draft.
-   Next, it sends the draft and evidence to the Verifier Agent, which checks the claims and returns the final verified report.
-   During the session, the latest query and retrieved evidence are stored in memory for follow-up questions.
-   In follow-up questions, the orchestrator may reuse cached evidence instead of calling the Retriever Agent again, then continue with the Writer Agent and Verifier Agent to generate the final response.
-   The code runs the steps in a fixed order, so no model plans the steps. A routing call to Jev takes about 0.2 s.
-   If Jev fails, the LLM answers the same questions, and the same code selects the route. This fallback takes about 3 s.

Note: The orchestrator has a guardrail that keeps the system focused on research and factual questions. It refuses unrelated general tasks such as coding help or simple math because the goal of the system is to function as a research assistant.

## Project Structure

```text
.
├── data/                         # Runtime data, created at runtime (not in git)
│   ├── memory.db                 # SQLite session memory
│   ├── qdrant_storage/           # Local Qdrant vector store
│   └── eval/                     # Memory and vector store of the eval runs
├── docs/                         # Default PDF files
├── evals/                        # Evaluation harness of the agents
│   ├── PLAN.md                   # Evaluation plan: scenarios, checks, gates and phases
│   ├── run.py                    # Command that runs one suite
│   ├── datasets/                 # Reviewed items, one JSON file for each suite
│   ├── baselines/                # Metrics of main, one JSON file for each suite
│   ├── evaluators/               # Code checks of the suites
│   ├── fixtures/
│   │   ├── evidence/             # Frozen evidence packs for the writer and the verifier
│   │   └── web/                  # Recorded Tavily results for the web items
│   └── reports/                  # Run reports (not in git)
├── src/rag_researcher/
│   ├── agents/                   # Orchestrator, retriever, writer and verifier
│   ├── retrieval/                # PDF ingestion, Qdrant search and Tavily web search
│   ├── ui/                       # Gradio app and UI handlers
│   ├── cli.py                    # CLI entry point
│   ├── config.py                 # File paths and model names
│   ├── evidence.py               # Typed evidence that the agents pass on
│   ├── llm.py                    # Chat model and LangChain agent runner
│   └── memory.py                 # SQLite session memory
├── tests/                        # pytest tests (no API keys necessary)
├── .env                          # Local API keys (not in git)
├── .env.example                  # Template for .env
├── .pre-commit-config.yaml       # Git pre-commit hooks
├── .python-version               # Python version for uv
├── AGENTS.md                     # Rules for coding agents, such as the commit format
├── LICENSE                       # MIT License
├── pyproject.toml                # Package, dependencies, Ruff and Pyright settings
└── uv.lock                       # Exact versions of all packages
```

## Setup Project

### Prerequisites

-   [uv](https://docs.astral.sh/uv/getting-started/installation/)
-   OpenAI API key
-   Tavily API key
-   Langfuse API keys (optional, to send traces)

### Installation

1. Clone the repository:

```bash
git clone https://github.com/mplaine/multi-agent-rag-researcher.git
cd multi-agent-rag-researcher
```

2. Install Python and the dependencies:

```bash
uv sync
```

    This command creates the `.venv/` environment. It installs the Python version from `.python-version`, the package versions from `uv.lock` and the project itself in editable mode.

3. Copy the `.env.example` template to a new `.env` file:

```bash
cp .env.example .env
```

4. Open `.env` and set `OPENAI_API_KEY`, `TAVILY_API_KEY` and `TYPESAFE_API_KEY` to your API keys.

    Without `TYPESAFE_API_KEY`, the LLM routes each turn, and each turn takes about 3 s more.

    To send traces to Langfuse, also set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`. See [Trace with Langfuse](#trace-with-langfuse).

    To run the evaluation suites, also set `ANTHROPIC_API_KEY`. See [Evaluate the agents](#evaluate-the-agents).

    Git ignores the `.env` file, so your keys stay out of the repository. The apps load `.env` at startup. A variable that you set in the shell overrides the value in `.env`.

5. Place the PDFs you want to index in the `docs/` folder, or upload PDFs later through the UI. The project already includes existing PDFs in `docs/`, currently `Gemma 3 Technical Report.pdf` and `DeepSeek-V3.2.pdf`, so you can use those directly or replace them with your own documents.

## Run Project

Start the command-line app:

```bash
uv run rag-researcher
```

The `uv run` command uses the project environment. You do not have to activate it.

When the CLI starts, it ingests the PDFs in `docs/` into the local Qdrant store. Type `q` or `exit` to end the session.

## Run UI for Multi-Agent Chat

Start the Gradio UI:

```bash
uv run rag-researcher-ui
```

The UI automatically loads the default PDFs from `docs/` on startup. If you upload new PDFs, they replace the active indexed document set for that UI session.

## Use another model provider

The agents use LangChain chat models, so they can use a model from another provider, such as Anthropic, Google or Ollama.

1. Install the LangChain package of the provider, for example `uv add langchain-anthropic`.
2. Add the API key of the provider to `.env`, for example `ANTHROPIC_API_KEY`.
3. In `src/rag_researcher/config.py`, set `LLM_MODEL` to `"<provider>:<model>"`, for example `"anthropic:<model-name>"`.

The reasoning settings apply only to OpenAI models. The embeddings always use OpenAI, so `OPENAI_API_KEY` is always necessary.

## Trace with Langfuse

The app sends traces to [Langfuse](https://langfuse.com) when `.env` contains the Langfuse keys. Without the keys, the app works as usual and sends no traces.

1. Create a project in Langfuse. Then open **Settings > API Keys** and create a key pair.
2. In `.env`, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to the key pair.
3. Set `LANGFUSE_BASE_URL` to the region of your project. The default is the EU region, `https://cloud.langfuse.com`. The US region is `https://us.cloud.langfuse.com`.
4. Start the CLI or the UI, and ask a question.

Each question makes one trace with the name `answer-query`. The trace contains these observations:

-   The routing call to Jev, `route-turn`, with the answers, the route and the token usage. If Jev fails, `route-turn` has the level `WARNING` and contains the `route-turn-fallback` model call.
-   The agents: `retriever-agent`, `writer-agent` and `verifier-agent`
-   The tool calls of the agents, such as `retrieve_document` and `web_search`
-   The model calls, with the model name, the token usage and the cost: `plan-retrieval`, `draft-report` and `check-report`
-   The retrieval steps: `search-documents` and `search-web`, and the `embed-texts` embedding requests

All traces of one chat have the same session ID, so the Langfuse **Sessions** view shows the full chat. Each PDF ingest makes one trace with the name `ingest-documents`.

To turn off the traces and keep the keys, set `LANGFUSE_TRACING_ENABLED=false`.

## Evaluate the agents

The `evals/` folder holds the evaluation harness. [evals/PLAN.md](evals/PLAN.md) gives the plan, the scenarios, the checks and the gates.

Code checks and three LLM judges score each item run. The judges use Claude Haiku 5.5, so `.env` must contain `ANTHROPIC_API_KEY`. Without the key, each judged item run is invalid.

-   `answer_correct` checks that the answer has the expected key facts.
-   `grounded` checks that the evidence supports each factual claim of the answer.
-   `citation_supports_claim` checks that each cited page or web page supports the sentence that cites it.

The writer, verifier and e2e suites use the judges. The retriever and orchestrator suites use only code checks.

1. Run the end-to-end suite:

```bash
uv run python -m evals.run --suite e2e --trials 3
```

    The run calls the models, so it costs money. On 2026-12-13, this run cost about $0.16 and took about 6 minutes. The agents cost about $0.11, and the judges cost about $0.05. It uses the recorded web results in `evals/fixtures/web/`, so it does not call Tavily.

    To test only the retriever agent, use `--suite retriever`. This suite costs less, because only the retriever calls the model. To test only the routing of the orchestrator, use `--suite orchestrator`. This suite uses fake workers, so only the router calls Jev, and no agent calls the model. To test only the writer, use `--suite writer`. This suite reads frozen evidence from `evals/fixtures/evidence/`, so only the writer calls the model. To test only the verifier, use `--suite verifier`. This suite gives the verifier drafts with seeded defects and correct drafts on the same frozen evidence.

2. Read the summary in the terminal. The summary gives the path of the full report in `evals/reports/` and a link to the experiment in Langfuse.

The runner has these options:

-   `--items <id>,<id>` runs only these items of the dataset file of the suite, for example `evals/datasets/e2e.json`.
-   `--record-web --trials 1` calls Tavily and records new web results.
-   `--save-baseline` saves the metrics to `evals/baselines/<suite>.json`. Later runs compare with this baseline. Save a baseline from a run on `main` with 3 trials. The runner saves the baseline only when no item run is invalid and no gate fails. To accept a planned change in a relative gate, delete the baseline file and run again.

To upload the reviewed items of each suite to the Langfuse dataset `rag-researcher/<suite>`, run this command:

```bash
uv run python -m evals.sync_datasets
```

To check a judge against its labels in `evals/calibration/<judge>.json`, run this command:

```bash
uv run python -m evals.calibrate --judge grounded
```

The command accepts the judge when it agrees with at least 85% of the pass labels and at least 85% of the fail labels. It accepts no judge before the project owner reviews each label. Run it after each change to the prompt of a judge.

The exit code is 0 when all gates pass, 1 when a gate fails and 2 when an item run is invalid. The runner keeps its memory and its index in `data/eval/`, so it can run while the UI runs.

## Development

The project uses these tools to check code quality:

-   [Ruff](https://docs.astral.sh/ruff/) finds lint errors and formats the code.
-   [Pyright](https://microsoft.github.io/pyright/) checks the types.
-   [pre-commit](https://pre-commit.com/) runs Ruff and Pyright before each commit.
-   [pytest](https://docs.pytest.org/) runs the tests.

The `pyproject.toml` file holds the settings for Ruff and Pyright. The `uv sync` command installs these tools from the `dev` dependency group.

To add a package, use this command:

```bash
uv add <package>
```

Install the Git hook:

```bash
uv run pre-commit install
```

After this step, each `git commit` runs the checks. Ruff checks the staged Python files, and Pyright checks the full project. If a check fails, Git stops the commit. Ruff can fix some errors itself. If Ruff changes a file, add the file again and commit again.

To run all checks on all files, use this command:

```bash
uv run pre-commit run --all-files
```

To run each tool alone, use these commands:

```bash
uv run ruff check --fix
```

```bash
uv run ruff format
```

```bash
uv run pyright
```

To run the tests, use this command:

```bash
uv run pytest
```

The tests use fake model replies, fake embeddings, an in-memory Qdrant and a temporary SQLite database. Thus they do not call OpenAI, Tavily or Langfuse, and they do not change the `data/` folder.

## Notes

-   The app keeps session memory in `data/memory.db`.
-   The app keeps the local Qdrant data in `data/qdrant_storage/`.
-   Each set of PDFs has its own Qdrant collection. If the PDFs do not change, the app does not embed them again.
-   The system is designed for research and factual question answering, not for unrelated general-purpose tasks.

## Credits and license

This project is a fork of [ayoolaolafenwa/multi-agent-rag-researcher](https://github.com/ayoolaolafenwa/multi-agent-rag-researcher) by Ayoola Olafenwa.
The original project holds the orchestrator, the worker agents, the Qdrant retrieval, the Tavily web search, the SQLite memory and the Gradio UI.

Markku Laine maintains this fork. The fork takes the project from a demo toward a production-ready product that a team can maintain, test and measure. These are the main changes:

-   Structure: The code is an installable package in `src/rag_researcher/`. One module holds the configuration, and the agents pass typed evidence.
-   Dependencies: uv installs the pinned versions from `uv.lock`. The apps read the API keys from a `.env` file.
-   Agents: The agents use LangChain `create_agent`, so they can use a model from another provider. Fixes to the prompts make the citations match the evidence and keep a disagreement between sources in the answer.
-   Code quality: Ruff, Pyright and pre-commit check each commit. `AGENTS.md` gives the rules for coding agents, such as the commit format.
-   Tests: The pytest tests use fake models, so they need no API keys.
-   Observability: The app sends traces of the agents and the model calls to Langfuse.
-   Evaluation: The `evals/` folder holds five evaluation suites with reviewed datasets, code checks, gates and baselines.

The project uses the MIT License. The [LICENSE](LICENSE) file keeps the copyright notice of the original project, because the license requires it.
