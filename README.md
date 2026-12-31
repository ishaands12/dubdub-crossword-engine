# Dubdub crossword engine

Python 3.11+ engine that creates a 9×9 news crossword, plays it as three fixed personas, and updates the creator's policy from the attempts. It uses the standard library.

## Set up

From the repository root, check that you have Python 3.11 or newer and create a virtual environment. The commands below need no package install.

```sh
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

## Verify the submitted learning run offline

```sh
python3 -m unittest discover -s tests -p test_replay.py -v
```

This check starts from the original creator policy and reads all 120 logged attempts in [examples/replay](examples/replay). It recomputes each persona's score, every round's before-and-after estimates and the final policy. The article bodies are unnecessary for this check. For example, round one's first attempt shows the sports fan guessing ABORT with five unknown letters, headline access, and a clue based on the article body. That miss contributes to the `body/headline/none` estimate.

The baseline and trained policies each reached the 5–6 target on 7 of 9 held-out persona plays. Both had zero early stops. The creator learned from the attempts, and the aggregate held-out result tied.

## Train on real news

Run from the project directory with internet access. The five dates may be supplied in any order. The trainer runs them chronologically.

```sh
python3 -m crossword_engine train \
  --dates 2025-01-20 2025-01-21 2025-01-22 2025-01-23 2025-01-24 \
  --out out/training
```

The default source is The Guardian's dated section archives. Add repeatable `--section SLUG=TOPIC` options to pick sections, or `--feed URL=TOPIC` for RSS or Atom sources. Topics are `sports`, `entertainment`, `current_affairs`, and `other`. Feed entries must lead to accessible full articles. The default publication time zone is UTC.

Training saves the exact inputs locally in `news/` under the output directory. For a repeatable run, reuse these files or ingest individual days and pass five saved files to the trainer.

```sh
python3 -m crossword_engine ingest --date 2025-01-20 --out out/news-2025-01-20.json
python3 -m crossword_engine train --news day1.json day2.json day3.json day4.json day5.json --out out/cached-training
```

A corpus is a JSON object with `news_date` and an `articles` array. Each article has a title, URL, publication date, topic, and body. The creator builds fill-in-the-blank clue candidates from article headlines and body sentences and checks that the answer occurs in the stated source material. Articles may also provide existing `terms` with `answer`, `clue`, and `evidence` fields.

## Run a single round

```sh
python3 -m crossword_engine round --news examples/news.json --out out/round-1
python3 -m unittest discover -s tests -v
```

The bundled example contains fictional news and curated terms. The default puzzle ID is `round-N`. `--round-number` sets N, and `--puzzle-id` overrides the ID. Each invocation writes to a new directory.

## Results and learning

| File | Contents |
| --- | --- |
| `round-N/puzzle.json` | Grid, eight numbered source-linked entries, and the guesses each persona attempted |
| `round-N/play.jsonl` | Ordered attempts, crossing patterns, access level, evidence location, miss streaks, and entries left unattempted |
| `round-N/policy-before.json` and `round-N/policy.json` | Creator policy at the start and end of each training round |
| `improvement.json` | Five round entries with each persona's score and the policy estimates that changed |
| `initial-policy.json` and `policy.json` | Starting and final creator policies for a training run |
| `news/YYYY-MM-DD.json` | Dated input corpus used for that round |

A single-round run writes its puzzle, events, improvement entry, and updated policy directly to the output directory. Pass `--policy-in` to start from a saved policy.

## Evaluate and export the final puzzles

Ingest three unseen dates. Include the day before your local submission date. Use `--timezone` to select a publication calendar for that day. For example, `--timezone Asia/Kolkata` selects articles published in IST.

```sh
python3 -m crossword_engine ingest --date 2025-01-25 --out out/day1.json
python3 -m crossword_engine ingest --date 2025-01-26 --out out/day2.json
python3 -m crossword_engine ingest --date 2026-12-30 --timezone Asia/Kolkata --out out/day3.json
python3 -m crossword_engine evaluate \
  --training out/training --submission-date 2026-12-31 \
  --news out/day1.json out/day2.json out/day3.json \
  --out out/held-out
```

The evaluator loads the initial and final policies from the same training run and holds them fixed. Both creators rank the same candidate pool for each day. The output contains `comparison.json` with solve counts and target-band metrics across both policies, plus `final-1.json` through `final-3.json` from the trained creator.

The design follows Drizzy's public game state, runner-owned scoring, and ordered play events. The fixed lexical player sees a clue, visible crossings, and persona-filtered news. The runner owns the answer key and enforces each miss limit. The player is reproducible and can struggle with paraphrases. The automatic clues currently use masked news text.

The policy pools actual attempts by evidence location, article access, and visible crossings. Blank and incorrect guesses count as misses. Entries left unattempted are tracked separately. After each round, the trainer feeds the saved policy into the next creator while the player stays fixed. Use a separate held-out comparison to measure improvement.
