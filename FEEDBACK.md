# Feedback

Tried ML Model Auditor? Four answers help a lot:

1. Was the application easy to use?
2. Were the findings accurate and useful?
3. Did the application miss any important issues?
4. What would make the product more useful?

Answer at the bottom of the app, or open an issue in this repository. Please do not paste confidential code or data.

---

## Feedback received

Real feedback only. Get permission before naming anyone; a role ("data science student") is enough.

Answers are recorded as given. Three friends answered; the date each tried it and their roles were not recorded.

### F1: friend of the author, collected by 2026-12-18, via the author (channel not recorded)
- Ran it on: not recorded
- Easy to use? Yes
- Accurate and useful? Yes
- Missed anything? No
- Would be more useful if: N/A (no suggestion)
- Evidence: original reply kept by the author

### F2: friend of the author, collected by 2026-12-18, via the author (channel not recorded)
- Ran it on: not recorded
- Easy to use? Yes
- Accurate and useful? Yes
- Missed anything? No
- Would be more useful if: better UI
- Follow-up (asked what to change): "more user-friendly UI"
- Evidence: original reply kept by the author

### F3: friend of the author, collected by 2026-12-18, via the author (channel not recorded)
- Ran it on: not recorded
- Easy to use? Yes
- Accurate and useful? Yes
- Missed anything? No
- Would be more useful if: more features
- Evidence: original reply kept by the author

<!-- Copy this block for each response.

### F1: YYYY-MM-DD, role, channel (Reddit / Discord / in person / issue link)
- Ran it on: built-in example / own file; hosted app / own machine
- Easy to use?
- Accurate and useful?
- Missed anything?
- Would be more useful if:
- Evidence: link or screenshot path
-->

## Changes made because of feedback

| Feedback | What we changed | Commit | Confirmed with the user? |
|---|---|---|---|
| F2: "better UI", then "more user-friendly UI". Offered three concrete options, F2 chose a shorter report. | The report now opens with a "Fix this first" box (the most severe finding and its fix), then one line per finding that expands to show evidence and fix. Summary and limitations are folded away. The downloadable Markdown report is unchanged. The report section on screen went from about 2,100 to about 860 pixels tall for the built-in example. Before: [f2_before.png](docs/feedback/f2_before.png), after: [f2_after.png](docs/feedback/f2_after.png) | [4701170](https://github.com/kc3953/ml-model-auditor/commit/4701170) | Yes: after trying the live app, F2 said it is "better" (2026-12-18) |

<!-- Example of the format (not real): | F1 | Explained severity levels in the report | abc1234 | Yes, date | -->

## Feedback considered but not acted on

_None yet._
