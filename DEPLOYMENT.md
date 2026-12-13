# Deployment

## Before you start: the code must be in a public repository

The course requires a public repository, but `agentic-engineering-kevin` is private and holds graded coursework. The course rules also say not to make such a repository public. So publish **only this folder**, as its own repository.

Run from the root of the coursework repository, after committing this folder:

```bash
git subtree split --prefix=ml-model-auditor -b ml-model-auditor-public
git log --stat ml-model-auditor-public          # check: only project files, and no secrets
gh repo create ml-model-auditor --public --description "Agent that audits ML notebooks for leakage and misleading metrics"
git push https://github.com/kc3953/ml-model-auditor.git ml-model-auditor-public:main
```

`subtree split` creates a branch holding only this folder's files and commits, so no other coursework is included. Commit author names and emails do become public; GitHub offers a private `noreply` address if you prefer that.

To publish later changes, commit them here and run the first and last commands again.

## Streamlit Community Cloud

1. Create an OpenAI key used only for this app, in its own project with a **low monthly budget**. Anyone can use a public app.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, click **Create app**, then **Yup, I have an app**.
3. Choose the repository, branch `main`, and file path `app.py`. Pick a subdomain.
4. Open **Advanced settings**, select Python **3.12**, and paste into **Secrets**:

   ```toml
   OPENAI_API_KEY = "your-key"
   REPO_URL = "https://github.com/kc3953/ml-model-auditor"
   # Optional
   # FEEDBACK_URL = "https://forms.gle/..."   # lets people without a GitHub account reply
   # MAX_AUDITS_PER_SESSION = "5"
   # MAX_AUDITS_PER_DAY = "100"
   ```
5. Click **Deploy**, then run the acceptance test below in a private browser window.

The audit limits apply to your key only and reset when the app restarts, so the OpenAI budget is the real safety net. Leave out `OPENAI_API_KEY` to offer static checks and bring-your-own-key only.

## Run it locally instead

See the quick start in [README.md](README.md).

## Acceptance test for someone who is not the author (3 minutes)

1. Open the link, or follow the README on your own machine.
2. Leave **Built-in example** selected and press **Audit ML Pipeline**.
3. You should see at least four findings, including scaling before the split and accuracy on imbalanced classes, each with a cell number.
4. Press **Download report** and open the file.
5. Optional: upload a notebook of your own that contains nothing confidential.
6. Answer the four questions at the bottom of the page.

Record who ran it (a role is enough), the date and the outcome in [FEEDBACK.md](FEEDBACK.md).
