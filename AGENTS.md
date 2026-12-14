# AGENTS.md

This project is a multi-agent RAG researcher. An orchestrator and three worker agents answer questions from local PDFs and from the web. The README gives the setup, the run commands and the development tools.

## Checks

- Use uv for all Python commands: `uv sync`, `uv add <package>` and `uv run <command>`.
- Before each commit, run `uv run pre-commit run --all-files` and `uv run pytest`. The pre-commit hooks do not run the tests.
- The tests need no API keys. A CLI run or a UI run calls OpenAI, Tavily and TypeSafe, which costs money. It also sends traces to Langfuse.

## Secrets

The `.env` file holds real API keys, and Git ignores it. Show each key only as `<set>` or `<empty>`.

## Commits

Write each commit message in the Conventional Commits format, as the [Commitizen guide](https://commitizen-tools.github.io/commitizen/tutorials/writing_commits/) tells.

1. Write the subject line as `<type>(<scope>): <description>`.
2. Select the type from the table below.
3. Use the scope for the changed area, for example `agents`, `retrieval`, `ui`, `llm`, `memory`, `cli` or `deps`. The scope is optional.
4. Start the description with a lowercase verb in the imperative mood. The subject line completes the sentence "If applied, this commit will ...".
5. Keep the subject line near 50 characters, and end it without a period.
6. Put one change in each commit.
7. For a complex change, add a body after one blank line. Tell why the change is necessary, what changed and how the behavior differs from before.
8. For a breaking change, add a footer line that starts with `BREAKING CHANGE:`.

| Type | Use |
|---|---|
| `feat` | A new feature |
| `fix` | A bug fix |
| `docs` | A change to the documentation only |
| `style` | A change to the format only |
| `refactor` | A change to the structure that keeps the behavior |
| `perf` | A change that makes the code faster |
| `test` | A new test or a change to a test |
| `build` | A change to the build system or to the dependencies |
| `ci` | A change to the CI configuration |
| `chore` | Another change that does not touch the source or the tests |

Examples:

- `fix(llm): stop the extra request at the end of the tool loop`
- `build(deps): declare pydantic as a direct dependency`
- `test: add tests for the evidence and the memory`

## Branches

After you merge a branch into `main` and push `main`, delete the local branch. You need no approval for this step.

1. Switch to `main`.
2. Run `git branch -d <branch>`. Git deletes the branch only when `main` contains all of its commits.
3. If Git refuses, for example because a worktree uses the branch, keep the branch and tell the user why.
