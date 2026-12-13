# ML Model Auditor

An AI agent that reads a machine learning notebook or script and finds the mistakes that make a model look better than it is.

**Live demo:** https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/

![Findings from the built-in example](docs/report.png)

## The problem

A model with a 99% score may be excellent, or its scaler may have been fitted on the test set. Data leakage, shuffled time series and accuracy on rare classes raise no errors, and they are easy to miss in review.

## What it does

Upload a `.ipynb` or `.py` file, and optionally the CSV it uses. You get a report with the severity of each issue, the cell and line behind it, why it matters, and a fix. You can download it as Markdown.

| Check | Examples of what it finds |
|---|---|
| Data leakage | Scaling, imputation, feature selection or resampling before the split; target leakage; tuning or training on test data |
| Validation | No held-out data; scores on training data only; random splits of time series; the same patient or user in train and test |
| Overfitting | Large gaps between training and held-out scores in saved outputs; validation loss that rises |
| Metrics | Accuracy alone on imbalanced classes; regression metrics for a classifier; ROC AUC computed from hard labels; no metric at all |

Findings are **confirmed** when the static analysis traced the problem in the code or outputs, and **suspected** when they need your judgement. Your code is **never executed**.

## Quick start

You need Python 3.12 and, for AI agent mode, an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
git clone https://github.com/kc3953/ml-model-auditor.git
cd ml-model-auditor
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, keep **Built-in example** selected and press **Audit ML Pipeline**.

**Without a key**, the app starts in "Static checks only" mode, which is free and sends nothing to an AI provider. **With a key**, either paste it in the sidebar or set it before starting the app:

```bash
export OPENAI_API_KEY="your-key"   # Windows PowerShell: $env:OPENAI_API_KEY="your-key"
```

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | Enables AI agent mode | none |
| `AUDITOR_MODEL` | OpenAI model; must support tool calling and structured outputs | `gpt-6-luna` |
| `REPO_URL`, `FEEDBACK_URL` | Where the feedback section sends people | none |
| `MAX_AUDITS_PER_SESSION`, `MAX_AUDITS_PER_DAY` | Limits on audits that use the server's key | 5, 100 |

## How it works

```mermaid
flowchart LR
    U[Notebook or script<br/>+ optional CSV] --> P[Parser<br/>AST, nbformat]
    P --> A{{AI agent<br/>max 8 turns, 10 tool calls}}
    A <--> T1[check_leakage]
    A <--> T2[check_validation]
    A <--> T3[check_overfitting]
    A <--> T4[check_metrics]
    A <--> T5[inspect_dataset]
    A --> G[Grounding checks<br/>in code]
    G --> R[Audit report]
```

1. The parser turns the upload into syntax trees and saved text outputs.
2. A single agent reads the source and decides which tools to call and with what arguments, using OpenAI's native tool calling.
3. The tools are deterministic Python. They follow each variable to see which rows it holds, so they can tell "scaler fitted on everything, then split" from the correct order.
4. The agent explains the results for your pipeline and adds problems that rules cannot see, such as a feature that only exists after the outcome.
5. Code, not the prompt, enforces the rules. The agent cannot remove a confirmed finding. Its own findings must quote a line that exists in your file, and are always marked "suspected". If the API fails, you get the static results, clearly labelled.

## Evaluation

There are two sets of small synthetic pipelines with planted mistakes. Expected findings were written before any agent run on each set: [main](evaluation/expected.json), [held-out](evaluation/expected_heldout.json). A finding counts as correct only if it has the right category and points to the right place.

Measured on 2026-12-13 with `gpt-6-luna`, three runs per file:

| | Files (sound) | Precision | Recall | False positives | Completed |
|---|---|---|---|---|---|
| Main set, agent | 13 (2) | 91.8% | 100% (45/45) | 4 | 39/39 |
| Held-out set, agent | 6 (2) | 100% | 100% (12/12) | 0 | 18/18 |
| Main set, static checks only (1 run) | 13 (2) | 100% | 86.7% (13/15) | 0 | 13/13 |
| Held-out set, static checks only (1 run) | 6 (2) | 100% | 50% (2/4) | 0 | 6/6 |

On the main set an audit took a median of 4.7 s (longest 10.4 s) and about 3,400 input and 730 output tokens. The estimated cost was $0.0004, which is slightly flattering because repeated runs benefit from prompt caching. Details: [agent](evaluation/results/agent.md), [agent, held-out](evaluation/results/agent_heldout.md), [static](evaluation/results/static.md), [static, held-out](evaluation/results/static_heldout.md).

**Read these numbers with care.**

- The files are few and synthetic, and were written by the author of the checks. They show that the tool works as designed, not how it does on real projects.
- The main set is not an unbiased test. It exposed a bug in the static checks, and its first agent run ([precision 80.4%](evaluation/results/agent_before_prompt_change.json)) led to a prompt change. The held-out set was written before that change.
- One held-out label gave the wrong line number, so correct findings were scored as errors (75% precision and recall). The label was fixed and the set run again.
- All four remaining false positives were added by the agent, not by the static checks.

To reproduce:

```bash
pip install -r requirements-dev.txt
pytest                                      # unit tests, no API calls
python evaluation/run_eval.py --static      # free
python evaluation/run_eval.py --runs 3      # 39 audits with real API calls; add --heldout for the second set
```

## Privacy

- In AI agent mode, your code, markdown and text outputs are sent to OpenAI. So is a summary of the CSV: column names, types, counts and class shares. Raw rows are not sent, but class labels and the first and last date can appear as evidence.
- Requests are sent with `store=False`. OpenAI may still keep abuse-monitoring logs for up to 30 days; see [its data policy](https://developers.openai.com/api/docs/guides/your-data).
- The app keeps uploads in memory for the session and does not write them to disk or log them.
- Do not upload secrets or confidential work to a deployment you do not control.

## Known limitations

- It is an advisory tool. A clean report does not mean the model is correct.
- It understands pandas, scikit-learn, imbalanced-learn, XGBoost, LightGBM and Keras style code. For PyTorch training loops it relies on the agent alone.
- It sees one file at a time and does not follow imports into your own modules.
- It assumes notebook cells run from top to bottom.
- Overfitting can only be measured if both training and held-out scores are in the saved outputs. Scripts have no outputs.
- The agent's wording, and the findings it adds, can vary between runs.
- Limits: 2 MB of code, and a 20 MB CSV of which the first 100,000 rows are inspected.

## Project layout

```text
app.py                 Streamlit interface
auditor/parser.py      Upload parsing and limits
auditor/analysis.py    Static data-flow analysis
auditor/tools/         The four diagnostic tools
auditor/agent.py       Agent loop, grounding and fallback
examples/              Built-in demo
evaluation/            Benchmark, scoring script and results
tests/                 Unit tests
```

## Feedback

False alarms and missed issues are the most useful reports. Use the form at the bottom of the app, or see [FEEDBACK.md](FEEDBACK.md).

## License

[MIT](LICENSE)
