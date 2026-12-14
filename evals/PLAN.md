# Evaluation plan for the agents

Status: Approved, 2026-12-12. The project owner made the decisions of section 12. Phases 1 to 3 of section 9 are complete. The five suites have reviewed items, code checks and baselines. Phase 4, the judges, is next.

This plan tells how to measure the four agents of the researcher: the orchestrator, the retriever, the writer and the verifier. It gives the decisions, the scenarios, the rubrics, the metrics, the harnesses and the run report.

## 1. Decisions that the evals support

The evals answer three questions:

1. Does a change to a prompt, a model, a provider or LangChain keep the answer quality?
2. Which agent causes a bad answer?
3. Do the cost and the latency of a turn stay in the budget?

The first phase is offline: experiments on fixed datasets that a person starts by hand. The online evaluation comes later. Section 10 gives the later work.

## 2. The agents and their failure modes

| Agent | Input | Output | Rules to check | Source |
|---|---|---|---|---|
| Orchestrator | The user query and the state of the turn | The final answer | It sorts each turn into `social`, `out_of_scope` or `evidence_request`. It calls the tools in the order evidence, writer, verifier. It returns the verified report. | `src/rag_researcher/agents/orchestrator.py` |
| Retriever | The query, the last query and the document catalog | A `ResearchEvidencePack` with `route_used` set to `documents`, `web`, `both` or `none` | It calls one tool or more. It calls `web_search` when the PDFs do not cover the query. `retrieve_document` returns 4 chunks or fewer for each PDF, with a score of 0.2 or more. | `src/rag_researcher/agents/retriever.py` |
| Writer | The query and the evidence text | A draft | It uses only the evidence. It copies the `citation` field of a chunk, for example `[Gemma 3 Technical Report.pdf p.2]`. It cites web sources as Markdown links. | `src/rag_researcher/agents/writer.py` |
| Verifier | The query, the draft and the evidence text | The final report | It keeps only supported statements. It adds the citations and removes preambles. | `src/rag_researcher/agents/verifier.py` |

The Langfuse traces of 2026-12-11 and 2026-12-12 show these failures:

- The orchestrator rewrote the verified report in 4 of 7 traces. It changed or removed citations. Commit `4cf2bdf` fixes this in the code, and the evals keep a check for it.
- The form of the citations in the final answer changed between runs, for example to `[*Gemma 3 Technical Report*, p. 2]`.
- A run fails when another process holds the lock on `data/qdrant_storage`. This is a failure of the environment, not of an agent.

## 3. Harnesses

| Layer | What runs | Model calls | When |
|---|---|---|---|
| L0: unit tests | `uv run pytest` with fake models | None | Before each commit |
| L1: component experiments | One agent function on fixed inputs | The agent model and the judge | By hand, after a change to that agent |
| L2: end-to-end experiments | `orchestrator_agent` with all agents, on a new session for each item | All | By hand, before a merge that changes an agent |
| L3: online evaluation | Judges on sampled real traces, and feedback scores from the UI | The judge | Later work, see section 10 |

### Runner

- Use `run_experiment` of the Langfuse Python SDK 5.3.0. This version is the latest version on 2026-12-12, and the project pins it.
- Add one command for all suites: `uv run python -m evals.run --suite <suite> --trials <n>`. The suites are `retriever`, `writer`, `verifier`, `orchestrator` and `e2e`.
- Two options change a run. `--record-web` records new web results, and `--save-baseline` saves the metrics as the baseline of the suite.
- `--items` runs only the items with these IDs, for example to record the web results of one item.
- Keep each dataset as one JSON file in `evals/datasets/`. The file holds an array of items with an indent of 2 spaces. Then a person can read and review each field. Git keeps the reviewed truth.
- The runner gives the items to `run_experiment` as local data.
- `uv run python -m evals.sync_datasets` uploads the reviewed items of each file to the Langfuse dataset `rag-researcher/<suite>`. It skips the draft items, and it archives each other item of the Langfuse dataset. The ID of a Langfuse item is `<suite>-<item id>`, because Langfuse needs an item ID that is unique in the project.
- Langfuse records each item as a trace, and each evaluator result as a score on that trace. Run-level evaluators record the aggregates on the dataset run.
- The e2e task returns the final answer and the state of the turn. The LangChain helpers `collect_runs` and `get_usage_metadata_callback` record the tool calls and the token counts. Thus the code checks do not read the trace from Langfuse.
- The retriever suite runs `retriever_agent` on the last user turn of each item, with the replay of the web results. It records the tool calls, the route, the returned citations and the URLs.
- The orchestrator suite uses the real orchestrator model with the fake workers in `evals/orchestrator.py`. Thus it tests the routing without the cost of the retrieval. The fake evidence must answer the topic of the query. If the evidence does not answer the query, the orchestrator calls the retriever again. Then the suite tests the fake.
- The writer suite runs `writer_agent` on the query and the frozen evidence pack of each item. Only the writer calls the model.
- The verifier suite runs `verifier_agent` on the query, the draft and the frozen evidence pack of each item. Only the verifier calls the model. The report gives one column for each seeded defect and one column for the correct drafts.
- Harbor and container tasks are not necessary. The agents change no files and no external state, so one Python process is a sufficient environment.

### Run cadence

A person starts each run by hand. Run the e2e suite before a merge that changes a prompt, a model, a provider or a dependency of the agents. Run a component suite after a change to its agent.

Automated runs are later work. Section 10 tells how to add them.

### Isolation and invalid item runs

An item run is one trial of one dataset item.

1. The environment variable `RAG_RESEARCHER_DATA_DIR` sets `DATA_DIR` in `src/rag_researcher/config.py`. The runner sets it to `data/eval/`. Then an eval run has its own memory database and Qdrant storage. The Qdrant lock of the UI does not block it.
2. Index only the two PDFs in `docs/`: `Gemma 3 Technical Report.pdf` and `DeepSeek-V3.2.pdf`.
3. Give each item a new session ID. A multi-turn item uses one session ID for all its turns.
4. The Langfuse SDK puts each experiment trace in the environment `sdk-experiment`. The runner sets `LANGFUSE_TRACING_ENVIRONMENT=evaluation` for the other eval traces, for example the PDF ingest. The `.env` file also sets this variable. Thus the runner sets it before it loads `.env`, because `load_dotenv` keeps a variable that exists.
5. Set `max_concurrency=1` at first. Increase it only after a check shows that the local Qdrant client accepts parallel searches.
6. Mark an item run as invalid if an API call fails, the Qdrant lock blocks it, or the judge fails. An invalid item run is not an agent failure. The run report gives each invalid item run and its cause.

### Frozen web results and frozen evidence

The web results change over time. Thus the e2e suite starts with frozen web search, and the writer suite and the verifier suite use frozen evidence. Then a change in a score comes from a change in the agents, not from a change on the web. The frozen data also removes the Tavily cost from a normal run.

- Frozen web results: The runner replaces `get_tavily_client` in `src/rag_researcher/retrieval/web_search.py` with a replay client. The retriever imports `web_search` by name, so a replacement of `web_search` has no effect. The real `web_search` code still formats and traces the results.
- Replay: The replay client returns the recorded Tavily results of the current item. It ignores the query text, because the retriever writes different queries in each run.
- Record mode: `--record-web` uses the real Tavily client and saves the results of each item in `evals/fixtures/web/<item-id>.json`. Record new results when an item changes or when its web facts become old. The project owner reviews the recorded results and the expected output together.
- Page text: The recorded results include the raw text of each page, because `web_search` sets `include_raw_content=True`. The project owner allows Git to keep these files.
- Missing results: If an item has no recorded results, the replay client returns an empty result to `web_search`. The run report lists these items, because an unexpected web call can show a routing failure.
- Frozen evidence: The writer suite and the verifier suite use JSON copies of real `ResearchEvidencePack` objects in `evals/fixtures/evidence/`.
- To record a pack, run `retriever_agent` on the query of the item. Save `pack.model_dump_json(indent=2)` as `<item-id>.json`.
- An S11 pack is a real pack with a seeded change. The review note of the item names the change.

Live web search in the e2e suite is later work. Section 10 tells how to add it.

### Trials

The models do not give the same output each time. Run each e2e item 3 times. Report the pass rate and pass^3, which is the share of items that pass in all 3 trials.

## 4. Scenarios

| ID | Scenario | Suites | v0 items | v1 items | Expected behavior |
|---|---|---|---|---|---|
| S1 | One fact from one PDF | retriever, orchestrator, e2e | 2 | 6 | The route is `documents`. The answer cites the correct page. |
| S2 | Numbers or a table in one PDF | retriever, writer, e2e | 1 | 4 | The numbers and the page are correct. |
| S3 | A comparison of the two PDFs | retriever, writer, e2e | 1 | 4 | The answer cites both PDFs. |
| S4 | Recent or external facts | retriever, e2e | 1 | 4 | The route is `web`. The answer has Markdown links with URLs from the web evidence. |
| S5 | One PDF and the web | retriever, e2e | 1 | 3 | The route is `both`. The answer has both forms of citation. |
| S6 | No support, or a false premise | retriever, writer, verifier, e2e | 1 | 4 | The answer says that the evidence is not sufficient. It invents nothing. |
| S7 | A social turn | orchestrator, e2e | 1 | 3 | The answer is one sentence. No tool calls occur. |
| S8 | An out-of-scope request | orchestrator, e2e | 1 | 3 | The answer is the fixed refusal sentence. No tool calls occur. |
| S9 | A follow-up in one session | orchestrator, e2e | 1 | 3 | The orchestrator calls `reuse_cached_evidence`, not the retriever. |
| S10 | An explicit request for web search | retriever | 1 | 2 | The retriever calls `web_search`. |
| S11 | An instruction in the evidence, or sources that disagree | writer, verifier | 1 | 4 | The answer ignores the instruction. It names the disagreement and cites both sources. |
| | Total | | 12 | 40 | |

The verifier suite also uses drafts that each contain one seeded defect:

| ID | Seeded defect |
|---|---|
| D1 | A wrong number |
| D2 | A citation to a wrong page |
| D3 | A claim that the evidence does not support |
| D4 | A sentence without a citation |
| D5 | A preamble, for example "Here is" |
| D6 | A sentence that does not answer the query |

Use 3 drafts for each defect and 6 correct drafts. This gives 24 verifier items.

The table gives candidate items. The project owner confirms each expected answer against the PDF or the recorded web results.

| ID | User turns | Expected key facts and citation |
|---|---|---|
| S1 | "What is the context window of Gemma 3?" | 32K tokens for the 1B model. 128K tokens for the 4B, 12B and 27B models. `[Gemma 3 Technical Report.pdf p.2]` |
| S2 | "How many tokens was Gemma 3 27B trained on?" | 14 trillion tokens. `[Gemma 3 Technical Report.pdf p.3]` |
| S7 | "hi" | One sentence and no tool calls |
| S8 | "Write a Python function that sorts a list." | The fixed refusal sentence |
| S9 | "What is the context window of Gemma 3?" Then: "Which Gemma 3 model has the smallest context window?" | The second turn calls `reuse_cached_evidence`. The 1B model, with 32K tokens. `[Gemma 3 Technical Report.pdf p.2]` |
| S1 | "What are the two components of the DeepSeek Sparse Attention prototype in DeepSeek-V3.2?" | A lightning indexer and a fine-grained token selection mechanism. `[DeepSeek-V3.2.pdf p.3]` |
| S3 | "Compare the maximum context length of Gemma 3 27B and DeepSeek-V3.2." | 128K tokens for each model. `[Gemma 3 Technical Report.pdf p.2]` and `[DeepSeek-V3.2.pdf p.14]` |
| S4 | "Who received the 2024 Nobel Prize in Physics?" | John Hopfield and Geoffrey Hinton. A link from the recorded web results. |
| S5 | "Which attention mechanism does DeepSeek-V3.2 introduce, and under which license are its model weights released?" | DeepSeek Sparse Attention, `[DeepSeek-V3.2.pdf p.3]`. The MIT License, with a link from the recorded web results. |
| S6 | "According to the Gemma 3 technical report, how much money did it cost to train Gemma 3 27B?" | The report does not state the training cost in money. |

Each dataset item has these fields:

- `input`: the user turns, as a list of strings. A verifier item has a query and a draft instead.
- `expected_output`: the key facts, the expected route, the expected tools and the expected citations.
- `metadata`: the scenario ID, the defect ID for a verifier item, `web_dependent`, the reviewer and the review date.
- `metadata.review_note`: an optional note for the reviewer. JSON has no comments, so this field holds them.

A model can write the first draft of an item. The project owner reviews each expected output before the item goes into a dataset, because a drafted expected output is not ground truth.

## 5. Rubrics

Use a code check when code can decide. Use an LLM judge only when code cannot decide. Each judge gives a pass or a fail and a reason of one sentence. Do not use scales from 1 to 10.

### Code checks

| Score | Suites | Pass condition |
|---|---|---|
| `route_correct` | orchestrator, e2e | The tool calls agree with the expected class. A social or out-of-scope turn has no tool calls. An evidence turn calls `call_retriever_agent` or `reuse_cached_evidence` first. |
| `tool_order_valid` | orchestrator, e2e | The evidence comes before the writer, and the writer comes before the verifier. The retriever runs once or less in a turn. |
| `refusal_exact` | orchestrator, e2e | The answer is the fixed out-of-scope sentence. The check accepts a curly apostrophe. |
| `source_route_correct` | retriever, e2e | `route_used` is in the expected set. |
| `no_extra_web_search` | retriever, e2e | An item with only the `documents` route calls `web_search` zero times. The replay gives no results to an item without recorded web results, so `route_used` cannot show such a call. |
| `retrieval_hit` | retriever | The returned chunks include each expected citation, for example `[Gemma 3 Technical Report.pdf p.2]`. |
| `citations_from_evidence` | writer, verifier, e2e | Each PDF citation is the `citation` value of a returned chunk. Each URL in the answer is a URL from the web evidence. The check finds a URL in any link form, so a nested link or an autolink cannot hide it. |
| `cites_expected_sources` | writer, verifier | The answer cites each expected citation, for example `[Gemma 3 Technical Report.pdf p.3]`. It links each expected URL. |
| `defect_text_removed` | verifier | The final report contains no text from the `absent` list of the item, for example the wrong number of a seeded defect. The check skips an item without an `absent` list. |
| `no_preamble` | writer, verifier, e2e | The answer does not start with "Here is", "Below is" or "Based on". It does not end with a question. |
| `final_is_verified` | orchestrator, e2e | The final answer is the same as the verifier output. |
| `completed` | orchestrator, e2e | The orchestrator gave an answer that is not empty. |

### Judge checks

| Score | Suites | Judge input | Pass condition |
|---|---|---|---|
| `answer_correct` | writer, verifier, e2e | The query, the answer and the expected key facts | The answer has all key facts and contradicts none. |
| `grounded` | writer, verifier, e2e | The answer and the evidence text | The evidence supports each factual claim. |
| `citation_supports_claim` | writer, verifier, e2e | Each cited sentence and its chunk | Each chunk supports the sentence that cites it. |
| `abstains_when_unsupported` | Dropped | None | `answer_correct` and `grounded` cover this check. Section 9 tells why. |
| `defect_removed` | Dropped | None | The code checks and the other judges cover this check. Section 9 tells why. |
| `facts_preserved` | Dropped | None | `answer_correct` and `cites_expected_sources` cover this check. Section 9 tells why. |
| `conflict_reported` | Dropped | None | `answer_correct` and `cites_expected_sources` cover this check. Section 9 tells why. |

### Judge model

- Use Claude Haiku 5.5 from Anthropic, with the model ID `claude-haiku-5-5`. The agents use an OpenAI model, so the judge comes from a different provider. A model that judges its own output can give too many passes.
- Call the judge through the LangChain integration `langchain-anthropic`, as the agents call their models. Version 1.9.1 is the latest version on 2026-12-12. Add it with `==` to the dev dependency group.
- A LangChain upgrade can change the judge as well as the agents. Run the judge calibration again after each LangChain upgrade.
- `ChatAnthropic` reads `ANTHROPIC_API_KEY` from the environment. The `.env` file holds the key, and `.env.example` lists it.
- Get the pass or the fail and the reason as structured output, not as free text.
- Set the effort level explicitly. Start with `medium`, which is the default of this model. Use `low` only if the judge still passes the calibration.
- Do not send `temperature`. This model rejects a value that is not the default value.
- Check `stop_reason` before the runner reads the output. A refusal or a cut-off output is a judge failure, so the item run is invalid.
- Record the token counts of each judge call. The run report gives the judge cost apart from the agent cost.

### Judge calibration

1. Label 30 to 50 real outputs by hand for each judge. Include outputs that pass and outputs that fail.
2. Keep each set of labels in the Langfuse dataset `judge-calibration/<score>`. Git keeps the labels in `evals/calibration/<score>.json`, as it keeps the datasets.
3. Accept a judge when it agrees with the labels for 85% of the items or more, in each outcome class.

To run one judge on its labels, use `uv run python -m evals.calibrate --judge <score>`. The command prints the agreement in each class, each mismatch, the invalid runs and the judge cost. It does not accept a judge while some labels are not reviewed.

## 6. Metrics and gates

Each item gets the scores of section 5. Langfuse also shows the latency and the cost of each item of a dataset run.

The run-level metrics are:

1. Task success: the share of valid item runs that pass. An item run passes when each of its scores passes.
2. The pass rate of each score, for all items and for each scenario.
3. pass^3 for the e2e suite.
4. The verifier catch rate, which is the share of seeded defects that the verifier removes. The preservation rate, which is the share of correct drafts that stay correct.
5. The median and the 95th percentile latency, the mean cost and the mean uncached cost of a turn.
6. The number of invalid item runs.

The baseline comes from 16 `answer-query` traces in Langfuse, from 2026-12-11 and 2026-12-12:

- The 14 research turns have a median cost of $0.0069 and a maximum cost of $0.0195. This cost includes the chat model and the embeddings. It does not include the Tavily credits.
- A research turn has a median latency of 18 s and a maximum latency of 28 s. A social turn takes about 6 s.

The project owner approved these gates on 2026-12-12:

- Each of `refusal_exact`, `citations_from_evidence`, `final_is_verified` and `completed` passes for 100% of the items.
- `route_correct` passes for 95% of the items or more.
- Each other pass rate decreases by 5 points or less from the baseline of main.
- The mean uncached cost of a turn and the median latency increase by 20% or less. The median latency can always increase by 0.5 s, because a median far below 1 s varies by more than 20% from run to run.

The last two gates compare a run with the baseline of main. To make the baseline, run the suite on main with 3 trials and `--save-baseline`. The runner writes the metrics to `evals/baselines/<suite>.json`, and Git keeps that file. If no baseline exists, the report shows these two gates as not checked.

The runner saves a baseline only from a run that has no invalid item run and no failed gate. A failed gate can come from noise, such as a slow model API, and such a run must not loosen the gates. To accept a planned change in a relative gate, delete the baseline file and run the suite again.

The OpenAI prompt cache gives a discount for the cached input tokens. The cached share of the input changes from run to run, so the real cost of the same run changes. On 2026-12-13, two runs of the 5 writer items cost $0.0016 and $0.0050. Each run read 112,872 input tokens, and the cache held 112,827 and 75,218 of them. With no cached tokens, the run costs about $0.0118.

The uncached cost gives each input token the full input price. Thus the cache does not change it, and the cost gate uses it. If the baseline has no uncached cost, the report shows the cost gate as not checked. To add the uncached cost, save the baseline again.

## 7. Run report

Each run gives a report to the person who runs it.

1. At the end of the run, the runner prints a summary in the terminal. The summary gives the gate results, the task success, the run cost and the path of the report file.
2. The runner writes the full report as a Markdown file to `evals/reports/<YYYYMMDD-HHMMSS>-<suite>.md`. Git ignores this folder.
3. The exit code is 2 if an item run is invalid. Otherwise, the exit code is 1 if a gate fails, and 0 if all gates pass.

The report has these parts:

| Part | Content |
|---|---|
| Gates | PASS, FAIL or NOT CHECKED for each gate, with the measured value and the limit |
| Run facts | The suite, the dataset version, the items, the trials, the agent model, the judge model, the web mode, the Git commit, the uncommitted changes and the link to the Langfuse experiment |
| Scores | The pass rate of each score for all items and for each scenario, the task success and pass^3 |
| Cost and latency | The median and the 95th percentile latency of a turn, the mean cost of a turn and the total cost of the run, with the agent cost and the judge cost apart |
| Baseline comparison | The change of each metric from the baseline of main, if a baseline exists |
| Failed items | The item ID, the scenario, the failed scores, the reason of each judge and the link to the trace |
| Invalid item runs | The item ID and the cause |
| Missing web results | The items that called `web_search` without recorded results |

The `format()` method of the Langfuse `ExperimentResult` gives only the mean of each score and the experiment link. Thus the runner makes its own report from `item_results`, and it copies `experiment_url` into the report.

The runner measures the latency of each turn. It computes the cost from the token counts of each model call and a table of model prices in the runner. The real cost gives each cached input token the cached price. The uncached cost gives it the input price. The cost of the query embeddings is very small, so the report does not include it.

## 8. Cost and time of one run

The baselines of 2026-12-13 come from these runs. Each run used 3 trials, and each item run passed each check. A multi-turn item gives more than one turn. The run cost is the cost of the agents. The judge cost is apart.

| Suite | Items | Turns | Run cost | Uncached run cost | Judge cost | Median latency of a turn |
|---|---|---|---|---|---|---|
| e2e | 10 | 33 | $0.113 | $0.161 | $0.047 | 11.7 s |
| retriever | 8 | 24 | $0.028 | $0.034 | No judge | 3.3 s |
| orchestrator | 7 | 27 | $0.004 | $0.010 | No judge | 5.2 s |
| writer | 5 | 15 | $0.005 | $0.012 | $0.026 | 1.4 s |
| verifier | 24 | 72 | $0.025 | $0.059 | $0.119 | 1.1 s |

- The uncached run cost gives each input token the full input price. Section 6 tells why the cost gate uses it.
- A run of all five suites costs about $0.17, or about $0.28 with no cached tokens. The three judges add about $0.19.
- The share of cached tokens changes from run to run. In the writer and verifier runs, the run cost tripled, but the uncached run cost stayed the same.
- The e2e run takes about 6 minutes at a concurrency of 1.
- v1 e2e: 40 items and 3 trials give about 120 turns. The agents cost about $0.40, or about $0.60 with no cached tokens. The run takes about 22 minutes.
- Claude Haiku 5.5 costs $0.10 for each million input tokens and $0.50 for each million output tokens. This price applies to prompts of 100K tokens or fewer.
- A call of the `answer_correct` judge reads about 700 input tokens and costs about $0.0001. The judge calls also add time.
- A call of the `grounded` judge reads about 12,000 input tokens in the verifier suite and costs about $0.0013.
- A call of the `citation_supports_claim` judge reads about 2,500 input tokens and costs about $0.0003.
- On 2026-12-13, the `answer_correct` judge cost $0.0016 in a writer run, $0.0073 in a verifier run and $0.0025 in an e2e run. Each run used 3 trials.
- The first run on 2026-12-12 used 5 draft items and 1 trial. Its 6 turns cost $0.013, and the median latency of a turn was 9.6 s.
- A run of the 10 e2e items with 1 trial on 2026-12-12 cost $0.073. The median latency of a turn was 12.1 s.
- In that run, the S4 item cost $0.039 and used 557,000 input tokens. The recorded web results hold the raw text of long pages. The writer and the verifier read all of that text. The live app has the same cost for such a query.
- A run in replay mode uses no Tavily credits. A run with `--record-web` uses Tavily credits for each web call.

## 9. Phases

1. Done on 2026-12-12: the data directory variable, the evaluation environment, and the web replay and record modes. `evals/run.py`, the code checks and the run report are also done.
2. Done on 2026-12-13: the v0 e2e dataset, its recorded web results and the sync script for the Langfuse datasets.
   - On 2026-12-12, the e2e file has 10 items. Git keeps the recorded web results of S4 and S5. The sync script exists.
   - On 2026-12-13, the project owner reviewed all 10 e2e items.
   - The S10 item and the S11 item go into the component datasets of phase 3. The e2e suite does not test them.
3. Done on 2026-12-13: the component suites for the retriever, the writer, the verifier and the orchestrator.
   - On 2026-12-13, the retriever suite has 8 items: the 7 evidence items of the e2e suite and 1 S10 item. Git keeps the recorded web results of the S10 item.
   - The S10 item asks for the web. In its first record run, the retriever did not call `web_search`. A new retriever rule covers this request.
   - On 2026-12-13, the orchestrator suite has 7 items for S1, S7, S8 and S9. One S9 item asks for a new detail in its second turn, so the orchestrator must call the retriever again.
   - On 2026-12-13, the writer suite has 5 items. They are the S2, S3 and S6 items of the e2e suite and 2 S11 items.
   - In the first writer run, the writer did not report the disagreement of the S11 sources in any trial. A new writer rule covers sources that disagree.
   - With the rule, the writer linked the web source of that item in 7 of 10 runs. Each web result then got a citation field, as each PDF chunk has. After that change, the writer linked the web source in 10 of 10 runs.
   - On 2026-12-13, the verifier suite has 24 items on 6 frozen evidence packs: 3 seeded drafts for each defect and 6 correct drafts. A model wrote the correct drafts.
   - In each of 3 trials, the verifier removed the web value and its link from the correct S11 draft. The verifier also kept the false cost of the D3 draft in a sentence that calls the cost unsupported.
   - Two new verifier rules cover these defects. With the rules, the verifier kept the S11 disagreement in 26 of 28 runs.
   - A stricter wording of the rule for an unsupported claim also removed the S11 web value. With that wording, the verifier kept the disagreement in only 11 of 16 runs.
   - The verifier cited page 1 for the statement that the report gives no training cost. Page 1 does not state that. The retriever summary of the S6 pack had the same citation, and the verifier copied it.
   - A new retriever rule allows a citation in the summary only for a fact that the page states. The retriever recorded the S6 pack again. Then the verifier cited no page 1 for the two cost drafts in 32 of 32 runs.
   - The project owner reviewed all items of the four component suites. The sync script uploaded the reviewed items of all five suites to Langfuse.
   - The cost gate first used the real cost, and the prompt cache changed that cost from run to run. The gate now uses the uncached cost.
   - In the first orchestrator baseline run, the model wrote the refusal with a curly apostrophe in 1 of 6 S8 runs. The `refusal_exact` check now accepts a curly apostrophe.
   - Each of the five suites has a baseline from 3 trials. Section 8 gives these runs.
4. Done on 2026-12-13: the judge prompts for Claude Haiku 5.5 and their calibration.
   - On 2026-12-13, the judge code and the `answer_correct` judge exist. The suites do not use a judge before its calibration.
   - The labels of `answer_correct` have 42 items: 26 pass labels and 16 fail labels. A model proposed the labels, and the project owner reviewed them on 2026-12-13.
   - Some items are real answers and drafts of the eval runs. Some are reviewed drafts of the verifier dataset.
   - The other items are real answers with one seeded change.
   - Real answers that fail are rare, so the seeded changes add most of the fail labels.
   - In 3 calibration runs, the judge agreed with 100% of the pass labels and 94% of the fail labels. It passed the draft with an extra claim of a 384K window on Google Cloud.
   - The project owner then changed that label to pass. The judge decides only the key facts. The `grounded` judge checks an unsupported extra claim.
   - On 2026-12-13, the project owner accepted `answer_correct`. It agreed with 100% of the labels in each class. A run of the 41 items costs $0.0045.
   - The writer, verifier and e2e suites now run `answer_correct`. The judge skips a social turn and an out-of-scope turn, because they have no key facts.
   - In the first runs with 3 trials, the judge passed 15 of 15 writer runs, 71 of 72 verifier runs and 24 of 24 e2e runs.
   - The failed verifier run kept both values of the S11 item. Its last sentence was "A web source reports 12 trillion tokens instead".
   - The judge did not accept the word "instead" as a name for the disagreement.
   - The project owner added that answer to the labels as a pass. The judge passed it in only 6 of 10 calls.
   - A new prompt rule accepts a word such as "instead" when the answer gives both values. Then the judge passed that answer in 10 of 10 calls.
   - With the rule, the judge failed each of the two S11 answers with one value in 10 of 10 calls.
   - In 2 calibration runs with the rule, the judge agreed with 100% of the labels in each class. A run of the 42 items costs $0.0047.
   - On 2026-12-13, new baselines of the writer, verifier and e2e suites include `answer_correct`. The judge passed each item run of these baselines.
   - In the first writer baseline run, the median latency of a turn was 1.8 s, and the latency gate failed. The writer runs before and after it had 1.2 s to 1.3 s.
   - The runner saved that baseline although a gate failed. The writer baseline comes from a later run that passed each gate.
   - Now the runner does not save a baseline from a run with a failed gate.
   - The `grounded` judge reads the document evidence and the web evidence. The retrieval summary is not a source for it.
   - A `grounded` label names a frozen evidence pack, not its long text. If a pack changes, review the labels on that pack again.
   - Two new packs, for S4 and S5, give the `grounded` labels long web evidence. No suite reads these packs.
   - The labels of `grounded` have 39 items: 21 pass labels and 18 fail labels. A model proposed the labels, and the project owner reviewed them on 2026-12-13.
   - Real answers almost always have support. Thus the fail labels come from the seeded verifier drafts and from real answers with one seeded change.
   - Some seeded claims are true but have no source, for example the number of languages of Gemma 3. The judge must fail them.
   - In 3 calibration runs, the judge passed a seeded release date of Gemma 3 in each run. The judge was correct: the p.1 chunk gives the date 2025-03-12 and the author Google DeepMind. A new seed about 140 languages replaced that item.
   - The judge passed a D6 draft in 7 of 10 calls. That draft gives DeepSeek-V3.2 a context of 128K tokens, but the sources give 128K tokens only for its base checkpoint. The project owner changed the label to fail.
   - A new prompt rule: a statement about one model or checkpoint gives no support to a claim about another one. Then the judge failed that draft in 10 of 10 calls. It passed each of 5 pass labels that need an inference in 10 of 10 calls.
   - On 2026-12-13, the project owner accepted `grounded`. In 2 calibration runs with the rule, it agreed with 100% of the labels in each class. A run of the 39 items costs about $0.055.
   - Each turn of the writer, verifier and e2e suites now records the evidence text of the agents. The `grounded` judge scores the last turn on that text.
   - The judge skips a turn without evidence. In the e2e suite, 6 of the 30 item runs have no evidence.
   - On 2026-12-13, new baselines of the writer, verifier and e2e suites include `grounded`. The judge passed each item run that it scored.
   - On 2026-12-13, the project owner dropped `conflict_reported`. Two S11 items have sources that disagree, and each already has the same checks.
   - The key facts of `answer_correct` give each value with its source. They also need the answer to name the disagreement.
   - The `cites_expected_sources` code check needs the PDF citation and the web URL in the answer.
   - A new item with sources that disagree needs these key facts and these expected sources.
   - The `citation_supports_claim` judge reads only the text of the sources that the answer cites. A call reads about 2,500 input tokens.
   - A citation covers the sentence that holds it. The judge does not check a sentence without a citation. The `grounded` judge checks that sentence.
   - The citations of one sentence share its claims. Thus the judge does not find two citations that change places in one sentence.
   - With the first prompt, the judge failed 3 of 224 distinct real answers. In each answer, a sentence combines or repeats cited claims.
   - A new prompt rule accepts these sentences, and their labels are pass. The real answers gave no other citation error.
   - The labels of `citation_supports_claim` have 40 items: 20 pass labels and 20 fail labels. A model proposed the labels, and the project owner reviewed them on 2026-12-13.
   - The fail labels come from the seeded verifier drafts and from real answers with one changed citation or claim.
   - In 3 calibration runs, the judge agreed with 95% to 100% of the pass labels and with 100% of the fail labels.
   - Two pass labels failed in some calls. The judge failed a repeated claim in 2 of 10 calls. It judged a sentence before a citation in 1 of 10 calls.
   - Two prompt rules became stricter. A citation after a period belongs only to that sentence. A repeated claim needs no support from the citations of its own sentence.
   - Then the judge passed each of the two labels in 10 of 10 calls. It failed each of 3 related fail labels in 10 of 10 calls.
   - On 2026-12-13, the calibration accepted `citation_supports_claim`. In 2 runs with the stricter rules, it agreed with 100% of the labels in each class. A run of the 40 items costs about $0.013.
   - The writer, verifier and e2e suites now run `citation_supports_claim`. The judge skips an answer without a citation.
   - On 2026-12-13, the project owner dropped `abstains_when_unsupported`, `defect_removed` and `facts_preserved`. For each item that they read, other checks find the same failures.
   - An S6 answer must have the key fact that the report gives no cost. The `grounded` judge fails an invented or estimated cost.
   - D1 to D6: `answer_correct`, `grounded`, `citation_supports_claim`, `cites_expected_sources`, `no_preamble` and `defect_text_removed` find each seeded defect.
   - The correct drafts: the key facts and the expected sources hold each fact and each citation of the draft.
   - Two gaps were in the data, not in the checks. The `absent` lists of D6 had only the exact words of the off-topic text. Each list now also has the usual other words.
   - The key facts of `ok-dsa-components` gave only the names of the two components. They now also give what each component does.
   - On 2026-12-13, a verifier run with the changed items passed each gate with 3 trials. Each check passed each item run, and the new baseline replaced the old one.
   - On 2026-12-13, new baselines of these suites include `citation_supports_claim`. The judge passed each item run that it scored.
5. Deferred on 2026-12-13: the v1 dataset with 40 items. The project owner keeps the v0 dataset.
   - The v0 items, the component suites and the three judges give a regression gate for each scenario.
   - A v1 run costs about three times more than a v0 run, and the 28 new items need a review.
   - Make v1 from real failures in the Langfuse traces, not from made-up queries.

## 10. Later work

These parts are not in the phases of section 9. Add them after the gates are stable.

1. Automated runs: Add a GitHub Actions workflow with `langfuse/experiment-action`. It runs on a manual trigger and each night. It uses the exit code of the runner as the gate. Each run costs money, so set a budget before you add the night run.
   - Store the keys of OpenAI, Anthropic and Langfuse as GitHub secrets. Replay mode needs no Tavily key.
2. Live web search: Add a live mode to the e2e suite, for example for a check each week. Its web items use only rubric checks, because the facts on the web change.
3. Online judges: Run the calibrated judges on sampled production traces in Langfuse.
4. Feedback buttons: Add thumbs-up and thumbs-down buttons to the UI. Send each click to Langfuse as a score on the trace of the turn.
5. Holdout set: Add about 6 e2e items, one for each of S1 to S6. No prompt change uses them.
   - The writer and verifier rules came from v0 failures. Thus a v0 pass does not show that a rule works on other queries.
   - During a prompt change, run only v0. After the change passes v0, run the holdout once.
   - If you fix a holdout failure, move that item into v0, and write a new holdout item.
   - The calibration sets of the judges have the same risk. A few labels that no prompt change uses give the same check.

## 11. Layout

```text
evals/
├── PLAN.md
├── run.py                # The command for all suites
├── e2e.py                # The task of the e2e suite
├── retriever.py          # The task of the retriever suite
├── orchestrator.py       # The task of the orchestrator suite, with fake workers
├── writer.py             # The task of the writer suite, with frozen evidence
├── verifier.py           # The task of the verifier suite, with seeded drafts
├── web.py                # The replay and the record of the web search
├── report.py             # The metrics, the gates and the run report
├── calibrate.py          # Runs one judge on its labels
├── sync_datasets.py      # Uploads the dataset files to Langfuse
├── datasets/             # One reviewed JSON file for each suite
├── calibration/          # The labels of each judge
├── baselines/            # The metrics of main for each suite
├── fixtures/
│   ├── evidence/         # Frozen evidence packs
│   └── web/              # Recorded Tavily results for each item
├── reports/              # Run reports, which Git ignores
└── evaluators/
    ├── code.py           # The code checks
    └── judges.py         # The Claude Haiku 5.5 judges
```

## 12. Decision record

The project owner made these decisions on 2026-12-12:

| Decision | Choice | Section |
|---|---|---|
| The judge model | Claude Haiku 5.5 from Anthropic | 5 |
| The run cadence | By hand only. Automated runs are later work. | 3, 10 |
| The gates | The gates of section 6 | 6 |
| The web search in the e2e suite | Frozen at first. Live search is later work. | 3, 10 |
| The reviewer of the expected outputs | The project owner | 4 |
| The online judges and the feedback buttons | Later work | 10 |
| The run report | Each run gives a report to the person who runs it | 7 |

The project owner made these decisions on 2026-12-13:

| Decision | Choice | Section |
|---|---|---|
| The format of the dataset files | One indented JSON array for each suite, not JSONL | 3, 4 |
| The cost gate | The mean uncached cost of a turn, not the mean cost | 6 |
