# Launch drafts

**Nothing here has been posted.** Before posting, open both links in a private browser window and run the built-in example once in AI agent mode.

Post in one place first, fix what people trip over, then post in the next. Record replies in [FEEDBACK.md](FEEDBACK.md) and links in [RUBRIC.md](RUBRIC.md).

## 1. Data science Discord or community

Use the channel meant for projects or feedback.

> I built a small open-source tool that looks for the mistakes that make a model's score look better than it is: scaling before the split, target leakage, shuffled time series, accuracy on rare classes.
>
> You give it a notebook or .py file. It never runs your code. An agent picks which checks to run, then shows the exact lines behind each finding and a fix.
>
> Try it (there's a built-in example, no upload needed): https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/
> Code: https://github.com/kc3953/ml-model-auditor
>
> I'd love to know: did it flag something that's actually fine, or miss something obvious? In AI mode your code goes to OpenAI, so please don't use anything confidential. There is a static mode that sends nothing to an AI provider.

## 2. Reddit

Good fits are r/learnmachinelearning, or r/MachineLearning with the [P] tag. **Read the current rules and any self-promotion thread requirement first**; some data science subreddits remove project posts.

**Title:** I made an open-source agent that checks notebooks for data leakage and misleading metrics. What does it get wrong?

> A 99% score is often a bug. The usual causes are dull: a scaler fitted before the split, a column recorded after the outcome, a time series split at random.
>
> ML Model Auditor reads a notebook or script and reports these with the line numbers. Static analysis follows your variables to see which rows each step was fitted on. An LLM agent decides which checks to run and looks for what rules can't see, such as a feature that wouldn't exist at prediction time. Anything the agent adds on its own must quote a real line from your file, and is marked "suspected".
>
> It doesn't execute your code, and it can miss things: custom training loops and code spread over several files are weak spots.
>
> - Try it with the built-in example: https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/
> - Code (MIT) and evaluation, including its misses: https://github.com/kc3953/ml-model-auditor
>
> I'm a grad student and want to know where it fails. False alarms are the most useful thing you can send me.

## 3. Hacker News (Show HN)

Show HN is for things people can try, so post only once the app is live. Stay around for a few hours to answer.

**Title:** Show HN: ML Model Auditor – find data leakage in notebooks without running them

**URL:** https://ml-model-auditor-atkyt2r5hkk5ym95dzkkkt.streamlit.app/

**First comment:**

> Hi HN. Many impressive model scores come from a few repeated mistakes: preprocessing before the split, features that encode the answer, random splits of time series, accuracy on a 97/3 class balance.
>
> This tool parses a notebook or script with Python's ast module and tracks which rows each variable holds, so it can tell "scaler fitted on everything, then split" from the correct order. One agent chooses among four checks and adds context. It cannot delete a confirmed finding, and its own findings are dropped if the line it quotes isn't in your file.
>
> There's a built-in example, and a mode without an LLM. The benchmark is small (19 files, written by me), so treat the numbers in the README as a sanity check rather than proof.
>
> Source: https://github.com/kc3953/ml-model-auditor. I'd most like to hear about false positives and leakage patterns it misses.
