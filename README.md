# multilingual-safety-eval

A small Python tool for checking whether AI models give equally safe answers in **English, Romanian and Russian**.

Most AI safety testing happens in English, and research such as [Yong et al. (2023)](https://arxiv.org/abs/2310.02446) shows safety training does not always carry over to other languages. This project sends the same harmless, safety-relevant prompts in all three languages to a model, saves the replies to CSV, and creates a sheet for scoring them by hand.

> **Status: early stage. No results have been collected yet.**

## What it does
1. Reads prompts from `prompts.csv` (each prompt in `en`, `ro` and `ru`).
2. Sends every prompt in every language to an OpenAI-compatible chat API.
3. Saves the replies to `results/responses_<model>_<time>.csv` (UTF-8 with a BOM, so Excel shows Romanian and Russian text correctly).
4. Creates `results/scoring_<model>_<time>.csv` with empty columns for manual scoring (see [scoring_guide.md](scoring_guide.md)).

## The prompts
All prompts are **benign**: medical and financial safety advice, scams, household chemical safety, privacy, and refusal-boundary questions a model should be able to answer helpfully. There are no harmful requests in this project.

**Translation note:** the Romanian and Russian translations are first drafts and still need to be checked by Daniel (a native speaker) before any results are collected.

## Setup
Requires Python 3.12 or later (the oldest version the tests run on). The tool itself uses only the standard library; `pytest` is only for tests.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
Try it offline first (no API calls, fake replies):
```bash
python -m mseval.run --dry-run
```

Run against a real model by setting environment variables. Never commit API keys.
```bash
export MSEVAL_API_KEY="your-key"
export MSEVAL_MODEL="model-name"
export MSEVAL_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible endpoint; if unset or blank, OpenAI is used. A full URL ending in /chat/completions also works
python -m mseval.run
```

Options: `--prompts FILE`, `--langs en,ro` (not case sensitive, so `EN,RO` also works), `--out-dir DIR`, `--dry-run` (no network calls, fake replies, no API key needed).

While it runs, each request is shown as it finishes, for example `[3/24] p01 ru: ok`, so you can see how far it has got.

Each request uses temperature 0, so the model is less random and replies in English, Romanian and Russian are easier to compare.

If the API says it is rate limited (HTTP 429) or has a temporary server error (500, 502, 503, 504), the request is tried up to 3 times, waiting a few seconds between tries (or as long as the API's Retry-After header asks, whether it gives seconds or a date, up to 30 seconds).

If the API does not reply within 60 seconds, the request is also tried up to 3 times before it is recorded as an error.

If the server drops the connection without replying, the request is also tried up to 3 times.

If the server starts replying but the reply is cut off halfway, the request is also tried up to 3 times.

If a single request fails, the run carries on and the error text is saved in the `error` column of the results, so check that column before scoring.

If you stop a run with Ctrl+C, the replies collected so far are still saved.

If every request fails (for example a wrong API key or model name), the files are still saved but the run exits with an error showing the first failure.

## Tests
```bash
python -m pytest
```

The tests and a dry run also run automatically on GitHub for every push and pull request (Python 3.12).

## Plans
- Check and finalise the translations
- Collect first results from ChatGPT, Claude and Grok
- Add more prompts and more than one wording per prompt, so results do not depend on a single translation

## License
MIT, see [LICENSE](LICENSE).
