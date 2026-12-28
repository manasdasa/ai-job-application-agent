# Job Application Agent

This is a small LangGraph learning project. It gets one job from a local file or from **Adzuna**, uses **Gemini on Vertex AI** to score it against a resume, and rewords true resume facts for that job. A person approves the result before it is saved. It never submits a job application.

## The graph

```
fetch_job -> normalize_job -> score_job -> tailor_resume -> human_review -> save_result
                                  |                              |
                                  v                              v
                        END if 0.7 or below               END if rejected
```

1. `fetch_job` gets one job from a local file or from Adzuna.
2. `normalize_job` turns it into one format: title, company, location, description, url, and source. Missing fields become `None`.
3. `score_job` scores the match from 0 to 1. A score of 0.7 or below stops the run.
4. `tailor_resume` gives each resume fact an ID (F1, F2, ...). Gemini picks up to 3 facts and rewords them, then code checks every bullet.
5. `human_review` pauses and shows any warnings, and each new bullet next to its original fact.
6. `save_result` writes a local JSON file, but only if you approve.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` yourself:

- **Gemini:** `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `GEMINI_MODEL`. Also sign in with Google Application Default Credentials.
- **Adzuna:** `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`, from https://developer.adzuna.com. These are only needed for `--query` without `--fake`.

If you already have a `.env`, add the two Adzuna lines instead of copying over it.

## Commands

```bash
# A real Adzuna job
python main.py start --query "data analyst" --where "Dallas" --pick 1 --thread-id real-1

# A local job file
python main.py start --job data/job_high.json --thread-id demo-1

# Look at a run, then approve or reject it
python main.py status --thread-id demo-1
python main.py resume --thread-id demo-1 --decision approve

# Offline demos
python main.py start --fake --query "data analyst" --thread-id demo-fake-1
python main.py start --fake --job data/job_high.json --thread-id demo-fake-2
```

- Use either `--job` or `--query`, not both.
- `--pick` chooses a result from the search. At most 20 results are fetched.
- A thread ID can be used only once, even if the run failed.
- You can close the terminal while a run is paused and resume it later. Checkpoints live in `checkpoints.sqlite`.

`--fake` makes no network calls and labels its output **FAKE**. With `--query` it reads 3 made-up jobs from `data/sample_adzuna.json` and ignores the search words and place. Scores come from `fake_score`, and the bullets are the first 3 facts with "FAKE rewording:" in front.

## Use your own resume

```bash
cp data/my_resume.example.json data/my_resume.json
python main.py start --job data/job_high.json --resume data/my_resume.json --thread-id mine-1
```

Replace every placeholder with short, true facts. Git ignores `data/my_resume.json`. Without `--fake`, the resume is sent to Gemini. A copy is also kept in the local `checkpoints.sqlite`.

## What Gemini sees

Both prompts send only the job's `title`, `company`, `location`, and `description`, and skip any that are missing. `fake_score` and other test-only fields are removed twice: `normalize_job` does not copy them, and the prompts use an allowed list.

## How bullets are checked

- **The fact ID must be real.** If not, the bullet is dropped.
- **Every number in the bullet must be in the original fact.** If not, the original fact is used word for word.
- **The bullet must not name anything from `missing_skills`.** If it does, the original fact is used word for word.

Every dropped or replaced bullet is recorded in `run_log`.

## Honest limits

**Adzuna descriptions are shortened.** The program never reads the full posting, so a score can miss important requirements. It shows a warning about this. Open the job link and read the full posting before you approve.

**The bullet checks cannot catch everything.** For example, they miss:

- a made-up skill that is not in `missing_skills`, or is worded differently there
- a made-up job title or a result with no number, such as "greatly improved speed"
- an exaggeration, such as "helped with" becoming "led"
- a real number used with the wrong meaning

Read each bullet against its original fact before you approve.

**Scores are one model's opinion.** They are not a measure of whether you would get the job.

**Your Adzuna key is kept out of messages, but links may show your app ID.** The program never prints or saves `ADZUNA_APP_KEY`. Adzuna's docs show job links with a `utm_source` value that looks like an app ID, so yours may appear in the printed and saved link.

**The earlier Stage 2 scores are not reliable.** The first real Gemini scores (0.95 high, 0.6 medium, 0.0 low) should not be trusted. The old scoring prompt sent the whole job file, so Gemini could see `fake_score`, the made-up answer. This is fixed, but the sample jobs have not been scored again.

## Real calls that are untested

Stages 3 and 4 and the scoring prompt fix were built without any real API calls. These have never been run for real.

Adzuna:

- a real search, including whether real replies match the format in `data/sample_adzuna.json`
- a real bad key, rate limit, or timeout, including whether Adzuna uses HTTP 401 or 403 for a bad key and 429 for a rate limit

Gemini:

- scoring with the fixed prompt
- the tailoring call (`tailor_with_gemini`), including whether Vertex AI accepts the `TailoredResume` shape
- how well Gemini follows the tailoring rules, and how often the checks replace a bullet
- a real tailoring failure, such as a timeout or a permission error
- scoring or tailoring with `--resume`

Together:

- a full real run, from an Adzuna search through scoring and tailoring to review

## Tests

```bash
pytest
```

Tests use fake replies and never call Adzuna or Gemini. They need no `.env` file, API keys, or Google login.

GitHub runs the same tests on every push and pull request, using `.github/workflows/tests.yml`. It only runs tests and does not deploy anything.
