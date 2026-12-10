<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/hero-dark.png">
  <img alt="CHAOS to MODEL. Messy documents in. Model-ready datasets out. Every row has a way back. The word CHAOS is printed across a pile of messy papers. Beside it, a page from an 1895 French book shows the boxes c2m found on it. A line runs from the number 1789 on that page, through a tangle, to a tag that reads: the way back, 1789, box 115,206 to 398,250, page 1, signed." src="docs/assets/brand/hero-light.png" width="880">
</picture>

<p align="center">
  <a href="#run-it"><b>Run it</b></a>
  &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a>
  &nbsp;·&nbsp;
  <a href="#under-the-hood"><b>Under the hood</b></a>
  &nbsp;·&nbsp;
  <a href="#follow-one-number"><b>Follow one number</b></a>
  &nbsp;·&nbsp;
  <a href="#where-it-stands"><b>Where it stands</b></a>
  &nbsp;·&nbsp;
  <a href="https://heavyblanketpizza.github.io/chaos-to-model-overview/"><b>Demos</b></a>
</p>

**Chaos-to-Model** (`c2m`) takes a messy folder of PDFs, scans, EPUBs, office files, saved web pages, and images and turns them into training datasets for text and vision models. Everything runs on hardware you control, and every single row remembers the exact file, page, and box it came from.

**Point it at a folder. Get a clean, signed dataset out.**

```bash
c2m make ~/Downloads
```

Run that inside an empty folder. It sets up a workspace right there and runs the whole path from raw files to a signed export. For what still needs a quick hand from you, jump to [Where it stands](#where-it-stands).

## Watch it run

<a href="https://heavyblanketpizza.github.io/chaos-to-model-overview/#live">
  <img alt="Terminal recording: c2m parses a two-page Korean scan, opens the extracted table beside its source page, compares three tools on the same file, and verifies a signed export." src="docs/assets/films/live-session.gif" width="880">
</a>

<sub>Recorded in early November 2026 at 2× speed against the real engine. The scan read, extracted table, source box, and signature check are live runs. The three-tool comparison reads saved benchmark output. Full narrated films live on the <a href="https://heavyblanketpizza.github.io/chaos-to-model-overview/">demo page</a>.</sub>

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/kpis-dark.svg">
  <img alt="A scanned 310-page guide: c2m extracted 203,577 characters, Unsloth refused the upload, NeMo Curator extracted 309. On 28 scanned pages c2m read 4,337 Korean characters against 162 for each of the other two. In 8 Korean PDFs c2m kept 6,727 table rows against 4,622 and 0. All of c2m's generated questions are in the passage's language, against 92.6% and 29.7%." src="docs/assets/charts/kpis-light.svg" width="880">
</picture>

<sub>Numbers from the 4 November 2026 benchmark. We gave c2m, Unsloth Data Recipes, and NVIDIA NeMo Curator the same 12 files and had the same local model write datasets from them. These counts show what each tool pulled out, not accuracy. Unsloth ran on default OCR settings, which cap uploads at 20 scanned pages; the rose guide had 37, so the upload was refused. NeMo Curator ran with a plain text-layer reader instead of its GPU PDF parser, so its first three cards show that reader. Full setup, caveats, and raw numbers are in the <a href="https://github.com/heavyblanketpizza/chaos-to-model-overview/blob/main/docs/benchmarks.md">public report</a>.</sub>

## Why this exists

Downloading an open model takes five minutes. Turning your own messy files into good training data is where projects quietly break.

- Tables collapse into a wall of loose numbers, and scanned pages come out blank.
- Two editions of the same book get split across training and testing, so your model cheats on text it already memorized.
- When a bad training example shows up later, nobody can tell which document or page put it there.

`c2m` keeps the whole job in one place. It reads messy layouts and scans, crops pages and figures for vision training, filters by your rules, and stamps a trail back to the source on every row.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/pipeline-dark.svg">
  <img alt="Six steps. 1 Ingest: keep every original file untouched and fingerprinted, with parsers in a macOS sandbox. 2 Read and crop: pull out text, tables, and layout, run vision OCR on hard scans, and save cropped pages and figures. 3 Clean and group: fix broken lines and tables, group editions of one book so test files stay out of training, and flag personal info. 4 Write and check: write text and vision Q&A on your Mac or a GPU, drop weak pairs with c2m vet, then grade with another model. 5 Export and sign: filter by your rights rules, screen text and images for test leaks, pack for your trainer, and sign the folder. 6 Inspect and test: open any row beside its source scan with c2m show -i, or train a small model on books it never saw. One command, c2m make FOLDER, runs steps 1 to 5 and resumes where you stopped. Every row keeps its source SHA-256, page and box, and full step history." src="docs/assets/charts/pipeline-light.svg" width="880">
</picture>

<sub>Want to run just one step at a time? See the command list under <a href="#run-it">Run it</a>.</sub>

Three rules hold from start to finish.

- **Your machine, your files.** Everything runs on your Mac with open models you download once, or you can point the writing and grading steps at a GPU box you rent. No AI provider sees your documents. Only one command, `c2m metadata describe`, hits the web to look up a title, author, or ISBN, and only when you ask for it.
- **Stop anytime without losing work.** Hit Ctrl-C whenever you want. The next run picks up right where you stopped. Even after a hard crash, you redo at most about 30 seconds of work. Only the final export folder gets written fresh each time.
- **Everything lands in one folder.** Search clean passages with `c2m search`, query every table in SQL with `c2m sql`, or inspect rows beside their scans with `c2m show -i`.

## Under the hood

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/architecture-dark.svg">
  <img alt="Architecture diagram of Chaos-to-Model. Top strip shows three engines: Runner (c2m make and c2m run with crash-safe resume), Local store (Lance, DuckDB, and cas/ in one folder), and Models (Mac MLX or a GPU pod running Docling, OCR, Gemma 4, and Qwen 4.0). Middle data flow takes PDFs, scans, EPUBs, Office, HTML, text, and images through Read and Crop, Clean and Guard, Generate, Check and Grade, and Export and Sign into a verified dataset folder with sft/, preference/, rl/, assets/, and model.sig. Bottom strip shows inspection and measurement commands: c2m show -i, c2m search and c2m sql, and c2m proxy and proxy-arms." src="docs/assets/charts/architecture-light.svg" width="880">
</picture>

<sub>One workspace folder holds your untouched originals, cropped figures, Lance and DuckDB tables, and search index. Docling parses files inside a macOS sandbox while PaddleOCR-VL and GLM-OCR handle hard scans. Gemma 4 and Qwen 4.0 handle writing and grading, locally on MLX or on a rented GPU pod.</sub>

## Follow one number

Every exported row carries the SHA-256 fingerprint of its source file, its exact spot inside that file, and every step and model that touched it. On a PDF or scan, that means the page and box around the text or figure. On an ebook, web page, or office file, it means the paragraph, figure, or table.

Run `c2m show ID` to open any row in the Signal Deck terminal view, or `c2m show -i` to browse rows interactively beside their source scans and cropped figures (inline images work in terminals with Kitty or iTerm2 graphics). Here is one number traveling from a scanned Korean page all the way into a signed export.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/story-dark.svg">
  <img alt="A scanned Korean rose guide, page 14: the 2019 cultivated area is 247 hectares. c2m parses the table and keeps its file hash, page, box and processing steps. A training question from the same guide cites its glossary entry on page 301. The research export of 3 November 2026 holding it is signed and verifies." src="docs/assets/charts/story-light.svg" width="880">
</picture>

## What you get

Every export lands in one clean folder you can hand straight to a trainer.

```text
exports/research/765e2d3f08f89a2b/
├── assets/                cropped figures and page images (included for vision exports)
├── data/                  clean text from each file, plus the lessons written from it
├── sft/                   questions and answers (text and vision)
├── preference/            a stronger answer paired against a weaker one
├── rl/                    tasks with an automatic checker that scores each reply
├── variants/              rewritten task forms for testing
├── questions/             questions written by a second model for testing (optional)
├── README.md              plain summary of what is inside
├── croissant.json         the same summary for automated tools
├── disclosure.json        where the data came from and how it was built
├── decontamination.json   proof that training text and images were checked for test leaks
├── manifest.json          every file with its size and SHA-256 hash
└── model.sig              your cryptographic signature over the whole folder
```

The folder layout matches a real export (`assets/` appears when vision rows ship). On the 6 November 2026 text benchmark, 12 documents in Korean, English, and French turned into 3,159 clean passages, 24,033 Q&A pairs, 3,623 preference pairs, and 10,105 checked tasks. Vision exports write directly for `mlx-vlm`, `trl`, `verl`, and `openai`, and check both text and images for near-duplicates of your held-out test set before signing.

## Run it

```bash
uv sync --frozen                    # once: builds .venv (on Linux add --extra cuda)
source .venv/bin/activate           # puts c2m on your path
mkdir ~/c2m-workspace && cd ~/c2m-workspace
c2m make ~/Downloads                # sets up a workspace here and runs steps 1 to 5
```

If your writing model is not running yet, the first run stops and tells you what is missing. Start the model, run the same command again, and it picks right back up. Run `c2m doctor` anytime to check your setup, `c2m status` to see your progress, or `c2m show -i` to inspect rows as they land.

<details>
<summary><b>Starting the models</b></summary>

Either start a model server yourself (`mlx_lm.server --model MODEL` on a Mac, or `uv run python -m scripts.serve_model run --role generator` on a rented Linux GPU pod for models like Gemma 4 or Qwen 4.0), or let `c2m make` start and stop it by uncommenting the `serve` line under `[generator]` in `c2m.toml`. For hard scans, uncomment the `serve` lines for the OCR readers. For figure descriptions, set `enabled = true` under `[figures]` and uncomment `serve` under `[figures.describer]`, replacing `<checkout>` with the path to this repo. To run `c2m proxy` on a vision (`mlx-vlm`) export, install `mlx-vlm` with `uv pip install mlx-vlm`.
</details>

<details>
<summary><b>Picking an export profile</b></summary>

- `quick` is the default for `c2m make`. It accepts files whose rights you have not marked yet and skips the judge model. Keep `quick` exports private and never publish them.
- `research` is also for private use, and turns on the second-model judge.
- `public` only includes documents you explicitly marked as public domain or openly licensed with `c2m rights set`.
</details>

<details>
<summary><b>Running one step at a time</b></summary>

| Step | Command |
| --- | --- |
| 1 Ingest | `c2m ingest` |
| 2 Read and crop, 3 Clean and group | `c2m run` |
| 4 Write and check | `c2m synthesize`, then `c2m vet` and `c2m judge` |
| 5 Export and sign | `c2m keygen` (once), then `c2m export PROFILE` and `c2m verify EXPORT_DIR` |
| 6 Inspect and test | `c2m show -i` or `c2m proxy EXPORT_DIR` |
</details>

## Where it stands

Honest snapshot as of 11 December 2026 on `main`.

- **Works end to end today.** All six stages and one-command `c2m make FOLDER` with crash-safe resume. Both text and vision datasets run start to finish. That covers page and figure cropping from PDFs, scans, EPUBs, office docs, and HTML, six vision example styles, automatic filtering with `c2m vet` that drops questions solvable without looking at the source text or image, grading with a second model family, signed exports for `mlx-vlm`, `trl`, `verl`, and `openai` with text and image leak checks, and the Signal Deck terminal viewer (`c2m show ID` and `c2m show -i`). Runs in Korean, English, and French on Apple Silicon. Writing, vetting, and grading also run on rented Linux GPU pods, verified end to end with Gemma 4 and Qwen 4.0 on RunPod.
- **Not proven on Linux yet.** Running steps 1 to 3 (ingest, read, and clean) over a full folder directly on Linux. The test suite passes on Linux CPU and steps 4 to 5 already run against Linux GPU pods, but we have not done a full Linux-hosted ingest and parse run yet.
- **Still needs a human.** Telling `c2m.toml` how to start your models. Marking what rights you hold on each document with `c2m rights set` before publishing anything. Calling tie-breakers on pages where two OCR readers disagree with `c2m review`. And labeling at least 200 example pairs (at least 50 in each language) with `c2m calibrate` before the judge model is allowed to filter an export, and even then only in languages where it agrees with you closely enough. All other quality and leak checks run automatically.

## In this repository

| Path | What it holds |
| --- | --- |
| `src/chaos_to_model/` | The engine, pipeline steps, local store, synthesis, export, and the `c2m` CLI |
| `tests/` | Unit and integration tests |
| `sidecar/` | Scripts that serve OCR readers and the optional local web-search helper |
| `scripts/` | Helpers for rented Linux GPU pods, plus license and security audits |
| `docs/assets/` | The hero image, live terminal recording, and dark/light charts on this page |

To work on the engine:

```bash
uv sync --frozen
make check           # format, lint, types, import rules, tests
make test-docling    # slower tests that run the real parser
```

---

<sub>Licensed under Apache-2.0 (see <a href="LICENSE">LICENSE</a>); each sidecar and model keeps its own license. Rose guide pages come from the Rural Development Administration (농촌진흥청) 농업기술길잡이 series. The page at the top is page 1 of <i>Contes pour les bibliophiles</i> by Octave Uzanne and Albert Robida (Paris, 1895), as c2m read it. The boxes are regions it found on the scan, the tag shows the page and box it recorded for the heading with 1789, and the export holding that row is signed and verifies. The public overview, with the benchmark report and films, lives at <a href="https://github.com/heavyblanketpizza/chaos-to-model-overview">chaos-to-model-overview</a>.</sub>
