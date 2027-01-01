# Agent instructions

Estimates BMI from a photo of a face. A Machine Learning II class project, kept runnable.

## Commands

| Command | What it does |
|---|---|
| `make sync` | Install the pinned environment (Python 3.12 with `uv`, Node with `npm`) |
| `make run` | Start the web app |
| `uv run python -m bmi photo.jpg` | Estimate without a browser |
| `make test` | All tests, with coverage |
| `make verify` | The full gate. Work is done when this passes after the last edit |
| `make hooks` | Install the git hooks, once per clone |

The first run downloads the face-embedding weights (107 MB) from GitHub.

## Where things are

| Path | Holds |
|---|---|
| `src/bmi/features.py` | The 535 inputs of the model, in training order |
| `src/bmi/pipeline.py` | Photo to estimate |
| `streamlit_app.py` | The web app |
| `web/` | The same pipeline as a static page that runs on a phone |
| `docs/handoff-ios-app.md` | Plan for the iPhone app with an on-device language model |
| `models/` | Model files, each pinned by hash in `src/bmi/assets.py` |
| `notebooks/` | The class work, kept as it was run. Not linted, and it needs data that is not here |

## Rules

- Change how a face is prepared only with a measurement, written up in `research/`.
- `web/js/` mirrors `src/bmi/`. Change both together, then run `uv run python web/tools/compare.py FOLDER`.
- Never commit face photos, or files that describe a person in them.
- A new model file gets its hash in `src/bmi/assets.py` in the same commit.
- Branch for each change, conventional commits, nothing reaches `main` without review.
- A failure solved once goes in `learnings/`.
- Unfinished work goes in `tasks/`, through the factory's `task` command.
