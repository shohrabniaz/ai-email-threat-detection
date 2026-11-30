# AI-powered Email Threat Detection and Classification System

**Author:** Md Shohrab Hossen Niaz
**Context:** UniSC Master of Cyber Security and Forensics — SCI700/701 Academic Project 2

An ML/NLP system that automatically analyses incoming emails and classifies them
as **legitimate, phishing, BEC, spam, scam or malicious**, returning a
confidence score and **plain-language reasoning** for every verdict. It is
designed to help a Security Operations Centre (SOC) triage suspicious email
faster and more consistently.

> ⚠️ **Honesty note on results.** The bundled model is trained on a **synthetic
> sample dataset** that ships with this repository. The near-perfect accuracy
> reported below reflects how cleanly separable that synthetic data is — it is
> **not** a measurement of real-world performance. To make real claims, retrain
> on a labelled corpus of real email. See [Limitations](#limitations).

![SOC dashboard classifying a phishing email](docs/dashboard.png)

## What it does

Mapped to the project brief:

| Brief requirement | Where it lives |
| --- | --- |
| Automated email ingestion and analysis | `src/ingest.py`, `src/email_parser.py` (parses `.eml` and structured/CSV input) |
| Threat classification across multiple categories | `src/model.py`, `src/classifier.py` (6 categories) |
| Confidence score per email | `Classification.confidence` + full probability distribution |
| Plain-language reasoning for each classification | `src/reasoning.py` + model term contributions |
| SOC analyst dashboard/interface | `src/api.py` + `src/templates/dashboard.html` |

**Categories:** `legitimate`, `phishing`, `bec` (business email compromise),
`spam`, `scam` (advance-fee / lottery), `malicious` (malware / malicious links).

## Architecture

```
            ┌─────────────────────────────────────────────┐
 .eml /     │  email_parser.py   normalise sender, subject,│
 JSON /     │                    body, URLs, attachments   │
 CSV   ───▶ └───────────────┬─────────────────────────────┘
                            │ ParsedEmail
                            ▼
            ┌─────────────────────────────────────────────┐
            │  features.py    TF-IDF (word + char n-grams) │
            │                 + named heuristic features   │
            └───────────────┬─────────────────────────────┘
                            │ feature matrix
                            ▼
            ┌─────────────────────────────────────────────┐
            │  model.py       One-vs-Rest Logistic         │
            │                 Regression (scikit-learn)    │
            └───────────────┬─────────────────────────────┘
                            │ category + probabilities
                            ▼
            ┌─────────────────────────────────────────────┐
            │  classifier.py  confidence + top terms       │
            │  reasoning.py   plain-language explanation    │
            └───────────────┬─────────────────────────────┘
                            ▼
              CLI (src/cli.py)   |   API + dashboard (src/api.py)
```

**Model.** A scikit-learn `Pipeline`: a `FeatureUnion` of
(1) word-level TF-IDF (1–2 grams), (2) character-level TF-IDF (3–4 grams, which
catches look-alike obfuscation such as `micr0soft` / `paypa1`), and
(3) a `DictVectorizer` over human-readable heuristic features (link counts,
IP-literal URLs, suspicious attachment extensions, urgency / financial /
credential / lottery lexicons, sender-vs-display-name impersonation, free-webmail
sender, ALL-CAPS ratio). The classifier is a One-vs-Rest `LogisticRegression`,
chosen because it trains in well under a second, exposes per-class coefficients
used to explain predictions, and produces a normalised probability distribution.

**Explainability.** Each verdict combines (a) the heuristic signals that fired
and (b) the word n-grams that most pushed the model toward the predicted class,
rendered as plain-language bullet points for the analyst.

## Dataset

The training data is **synthetic** and generated deterministically from
templates by `data/generate_sample_dataset.py` (default: 60 emails per category,
360 total). It is committed as `data/sample_emails.csv` so the project is
reproducible with no external downloads. Regenerate it with:

```bash
python -m data.generate_sample_dataset
```

The data is clearly labelled as synthetic everywhere it is reported. No real
mailboxes, tenant data or secrets are included. A few example `.eml` messages
for manual testing live in `samples/`.

## Evaluation (on synthetic data)

Reported by `python -m src.cli train`, using a stratified 75/25 train/test split
plus 3-fold cross-validation on the training split:

| Metric | Value |
| --- | --- |
| Samples | 360 |
| Classes | 6 |
| Held-out test accuracy | 1.00 |
| Cross-val accuracy | 0.996 ± 0.005 |

Again: these figures describe the **synthetic** corpus only. They demonstrate
that the pipeline learns the intended signals, not that it will perform this
well on real adversarial email.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # add -r requirements-dev.txt for tests/lint
```

## Run

```bash
# 1. Generate the sample dataset (already committed, but to be explicit)
python -m data.generate_sample_dataset

# 2. Train and save the model (prints honest evaluation metrics)
python -m src.cli train

# 3a. Classify a single email
python -m src.cli classify --eml samples/phishing_example.eml
python -m src.cli classify --subject "Verify your account" --body "Confirm your password: http://bad.test/login"
cat samples/bec_example.eml | python -m src.cli classify     # via stdin

# 3b. Bulk-classify a folder of .eml files or a CSV
python -m src.cli ingest samples/

# 4. Start the API + SOC dashboard
python -m src.cli serve         # http://127.0.0.1:8000
# or: python -m uvicorn src.api:app --reload
```

Convenience: `python -m src.cli run` trains the model if it is missing, then
classifies the sample dataset and writes a report to `output/`.

### API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | HTML SOC dashboard |
| `POST` | `/api/classify` | JSON `{sender, subject, body, attachments}` → verdict |
| `POST` | `/api/classify-eml` | raw `.eml` body (`text/plain`) → verdict |
| `GET` | `/api/categories` | list supported categories |
| `GET` | `/api/health` | liveness + whether the model is loaded |

```bash
curl -X POST http://127.0.0.1:8000/api/classify \
  -H 'Content-Type: application/json' \
  -d '{"sender":"ceo@gmail.com","display_name":"CEO","subject":"urgent wire","body":"process an urgent wire transfer, keep confidential"}'
```

## Test & lint

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The suite (50 tests) covers parsing, feature extraction, model training /
persistence, the classifier and its reasoning, bulk ingestion, the CLI, and the
API (including validation and error paths). Tests train a fresh model in a
session fixture, so no committed model artifact is required.

## Deploy

**Docker** (builds the dataset and trains the model into the image):

```bash
docker build -t email-threat .
docker run -p 8000:8000 email-threat
# open http://localhost:8000  — /api/health is wired as a container healthcheck
```

Configuration is environment-driven; see `.env.example`. There are **no secret
credentials** — the system runs fully offline on the bundled model.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request across Python
3.10/3.11/3.12: it installs dependencies, regenerates the dataset, runs
`ruff` (lint) and `pytest` (tests).

## Project layout

```
data/        sample dataset + deterministic generator
src/         parser, features, model, classifier, reasoning, ingest, API, CLI
src/templates/ dashboard HTML
samples/     example .eml files for manual testing
tests/       pytest suite
docs/        screenshots
Dockerfile, .github/workflows/ci.yml, .env.example
```

The `01_Design/`, `02_Evaluation/`, `evidence/` and `Final_Submission/` folders
are the academic portfolio artefacts that accompany the code.

## Limitations

- **Synthetic training data.** The shipped model learns from templated synthetic
  emails. It will miss attack styles not represented in those templates and must
  be retrained on real labelled email before any production use.
- **No live mailbox integration.** Ingestion reads `.eml` files or CSV; it does
  not connect to IMAP/Graph/Gmail APIs. That would be the next integration step.
- **Text + metadata only.** The system does not detonate attachments, follow or
  sandbox URLs, verify SPF/DKIM/DMARC, or inspect raw attachment bytes. It reasons
  over headers, text and surface signals (links, attachment names/extensions).
- **English-centric.** Lexicons and stop-words are English; other languages are
  not tuned.
- **Decision support, not ground truth.** Verdicts are advisory and intended to
  prioritise analyst attention, not to auto-action email.
- **Defensive scope.** This pack stays defensive; it classifies threats and does
  not generate malicious content or offensive tooling.
