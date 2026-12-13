# Rubric tracker

Status on 2026-12-13. **Done** means verified. **Needs you** means only the project owner can do it.

| Criterion | Points | Status |
|---|---|---|
| Built | 1 | Done |
| Shipped | 2 | Deployed; **AI agent key and an outside user need you** |
| Launch | 1 | Drafts written; **posting needs you** |
| Listen | 1 | Form and templates ready; **real feedback and a resulting change need you** |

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
| Public deployment | https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/ | Live and tested logged out in static mode on 2026-12-13. **Needs you:** AI agent mode is off until the app's secrets are set |
| Runs for someone who is not the author | Acceptance test in [DEPLOYMENT.md](DEPLOYMENT.md); who, when and result: _add here_ | **Needs you:** ask one or two classmates |

## Launch (1 point)

| Required | Evidence | Status |
|---|---|---|
| Announcement text | [LAUNCH.md](LAUNCH.md) | Done |
| Posted where users are | Link and screenshot: _add here_ | **Needs you** |

## Listen (1 point)

| Required | Evidence | Status |
|---|---|---|
| Easy way to give feedback | Four questions at the bottom of the app | Done; set `REPO_URL` or `FEEDBACK_URL` so answers reach you |
| Real feedback collected | [FEEDBACK.md](FEEDBACK.md) | **Needs you:** none yet |
| A documented change because of it | Table in [FEEDBACK.md](FEEDBACK.md) | **Needs you:** after feedback arrives |
