# Rubric tracker

Status on 2026-12-18. **Done** means verified. **Needs you** means only the project owner can do it.

| Criterion | Points | Status |
|---|---|---|
| Built | 1 | Done |
| Shipped | 2 | Done: deployed, and three people other than the author used it |
| Launch | 1 | Drafts written; **posting needs you** |
| Listen | 1 | Done: feedback recorded and one change shipped because of it |

## Built (1 point)

| Required | Evidence | Status |
|---|---|---|
| Working agent | [`auditor/agent.py`](auditor/agent.py); live runs in [`evaluation/results/`](evaluation/results/) | Done |
| README a stranger can follow | Steps run in a fresh clone and a clean environment, by the author's tooling, not yet by another person | Done |
| Open-source license | [MIT](LICENSE) | Done |
| Public repository | https://github.com/kc3953/ml-model-auditor | Done |

## Shipped (2 points)

| Required | Evidence | Status |
|---|---|---|
| Deployment configuration | [`requirements.txt`](requirements.txt), [`.streamlit/config.toml`](.streamlit/config.toml), [DEPLOYMENT.md](DEPLOYMENT.md) | Done |
| Public deployment | https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/ | Live. Built-in example tested logged out on 2026-12-18 in AI agent mode: 4 findings, about 13 s, about $0.001; feedback link works |
| Runs for someone who is not the author | Three testers, F1 to F3 in [FEEDBACK.md](FEEDBACK.md) | Done |

## Launch (1 point)

| Required | Evidence | Status |
|---|---|---|
| Announcement text | [LAUNCH.md](LAUNCH.md) | Done |
| Posted where users are | Link and screenshot: _add here_ | **Needs you** |

## Listen (1 point)

| Required | Evidence | Status |
|---|---|---|
| Easy way to give feedback | Four questions at the bottom of the app | Done; set `REPO_URL` or `FEEDBACK_URL` so answers reach you |
| Real feedback collected | F1 to F3 in [FEEDBACK.md](FEEDBACK.md); original replies kept by the author | Done |
| A documented change because of it | Shorter report for F2, commit [4701170](https://github.com/kc3953/ml-model-auditor/commit/4701170), with before/after screenshots in [FEEDBACK.md](FEEDBACK.md) | Done |
