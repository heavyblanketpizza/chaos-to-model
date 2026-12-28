<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/hero-dark.png">
  <img alt="CHAOS to MODEL. Messy documents in. Model-ready datasets out. Every row has a way back. The word CHAOS is printed across a pile of messy papers. Beside it, a page from an 1895 French book shows the boxes c2m found on it. A line runs from the number 1789 on that page, through a tangle, to a tag that reads the way back, 1789, box 115,206 to 398,250, page 1, signed." src="docs/assets/brand/hero-light.png" width="880">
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

**Chaos-to-Model** (`c2m`) turns messy folders of PDFs, ebooks, office docs, web pages, Markdown, plain text, LaTeX, and scanned images into training data for text and vision models. Everything runs on hardware you control across all 16 formats, and every row points back to its exact file, page, and box.

**Point it at a folder. Get a clean, signed dataset out.**

```bash
c2m make ~/Downloads
```

Run that inside an empty folder. It builds a workspace there, ingests, cleans, writes, and signs an export. Want the honest limits first? Read [Where it stands](#where-it-stands).

## Watch it run

<a href="https://heavyblanketpizza.github.io/chaos-to-model-overview/#live">
  <img alt="60-second terminal session of the Signal Deck running on 14 public-domain Project Gutenberg EPUBs including Contes pour les bibliophiles from 1895. Act 1 runs hardware checks and loads the C-17 cassette. Act 2 unfolds the banner into the cassette bay. Act 3 runs the 17-track Cassette Deck across Side A and Side B with spinning Braille reels, a 22-band harmonic-field FFT, a 3D molded cassette flip, and live illustrated page previews. Act 4 cascades into c2m show -i across five illustrated pages covering dual, text-only, and visual-only proofs, then sweeps through the Provenance Seal Cascade into the Verify and Audit console confirming 33 Ed25519-signed files." src="docs/assets/films/live-session.webp" width="880">
</a>

<sub>Rendered in December 2026 from the finalized 60-second Signal Deck demo on 14 public-domain Project Gutenberg EPUBs, including <i>Contes pour les bibliophiles</i> (1895, <code>pg61239</code>). You see Act 1 hardware checks and tape loading, the banner-to-cassette bridge, the 17-track Side A and Side B Cassette Deck with 22-band harmonic-field FFT waves and a 3D flip, the Ledger Tile Cascade into <code>c2m show -i</code> across five illustrated pages (dual, text-only, and visual-only proofs), and the Provenance Seal Cascade into the <code>c2m verify</code> audit console confirming 33 Ed25519-signed files. Full narrated films live on the <a href="https://heavyblanketpizza.github.io/chaos-to-model-overview/">demo page</a>.</sub>

`c2m make` runs inside the Signal Deck terminal view. It checks your hardware and workspace, unfolds into a 17-track cassette that reads and cleans on Side A, flips in 3D, and synthesizes and grades on Side B. Kitty, Ghostty, iTerm2, and WezTerm draw live page previews inline. Multiplexers like tmux and other terminals fall back to Unicode wireframes. When a run settles, press `i` to browse rows beside their source scans in `c2m show -i`, press `v` to open the `c2m verify` audit console, or press `b` to return to the deck. Want less chrome? Set `C2M_DECK=compact` or `C2M_DECK=plain`.

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/kpis-dark.png">
  <img alt="2 by 2 horizontal bar chart comparing c2m, Unsloth, and NeMo Curator on the same 12 files. On a 310-page scanned guide, c2m read 203,577 characters, Unsloth refused at its 20-page OCR limit, and NeMo Curator read 309. On 28 scanned Korean pages, c2m read 4,337 Korean characters, against 162 each for Unsloth and NeMo Curator. In 8 Korean PDFs, c2m kept 6,727 table rows, Unsloth kept 4,622, and NeMo Curator kept 0. On generated questions, 100% of c2m questions matched the source language, against 92.6% for Unsloth and 29.7% for NeMo Curator." src="docs/assets/charts/kpis-light.png" width="880">
</picture>

<sub>Numbers from the 4 November 2026 benchmark. We gave c2m, Unsloth Data Recipes, and NVIDIA NeMo Curator the same 12 files and had the same local model write datasets. These counts measure what each tool extracted, not accuracy. Unsloth ran with default OCR settings that cap uploads at 20 scanned pages, so it refused the 37 scanned pages in the rose guide. NeMo Curator ran with a plain text-layer reader instead of its GPU PDF parser, so its first three panels reflect that reader. Setup, caveats, and raw numbers are in the <a href="https://github.com/heavyblanketpizza/chaos-to-model-overview/blob/main/docs/benchmarks.md">public report</a>.</sub>

## Why this exists

Downloading an open model takes five minutes. Turning your own messy files into usable training data is where projects break.

- Tables collapse into scrambled numbers, and scanned pages come back blank.
- Two editions of one book land in both train and test, so your model cheats on text it already memorized.
- A bad training row shows up later, and nobody knows which file or page put it there.

`c2m` keeps the whole job in one folder. It reads hard scans and tables, crops pages and figures for vision runs, applies your rules, and stamps a source trail onto every row.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/how-it-works-dark.webp">
  <img alt="Symmetrical 2 by 2 animated showcase of how Chaos-to-Model works. Panel 01 Drop in your chaos shows a messy Downloads folder of 226 files sorting cleanly into organized folders. Panel 02 Keep layout intact scans page 14 of a Korean rose guide and preserves its heading, 3 by 8 table with 2019 value 247, and bounding box coordinates. Panel 03 Filter duplicates in layers passes mixed colored tokens through three wooden sieves for exact SHA-256 hash matching, near-duplicate MinHash plus LSH, and semantic embedding similarity. Panel 04 Write, check, and sign routes passages and crops through SFT, preference, and RL synthesis plus c2m vet and second-family judging into a signed sft/train.jsonl record sealed with model.sig Ed25519." src="docs/assets/charts/how-it-works-light.webp" width="880">
</picture>

<sub>Panels 01 and 03 use concept animations from the demo overview. Your source folder stays untouched, since c2m hashes and copies originals into the workspace instead of renaming or deleting them. Exact SHA-256 and near-duplicate MinHash filters run today, while embedding checks currently run for test-leak detection. Need one stage at a time? Open the command list under <a href="#run-it">Run it</a>.</sub>

Three rules hold every time.

- **Your files stay yours.** Run open models on your Mac, or send writing and grading to a GPU pod you rent. No third-party API sees your files. Only `c2m metadata describe` touches the web to look up a title, author, or ISBN, and only when you call it.
- **Ctrl-C is safe.** Stop whenever you want. Run the same command again and `c2m` picks up where it left off. Even a hard crash loses at most 30 seconds of work.
- **One folder holds it all.** Search clean passages with `c2m search`. Run SQL with `c2m sql`. Inspect any row beside its scan with `c2m show -i`.

## Under the hood

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/architecture-dark.webp">
  <img alt="Control Plane and Data Plane architecture diagram of Chaos-to-Model. The Control Plane links Signal Deck TUI (Boot POST, Cassette, c2m show -i) to Runner (c2m make, c2m run, crash-safe resume) and Local Store (Lance tables/, DuckDB, objects/sha256/, index/), alongside Compute and Models (Mac MLX, GPU Pod, Gemma 4, Qwen4). Below the plane divider, the Data Plane moves 16 formats (PDF and Scans, EPUB and Office, Web and Images) through Ingest and Sandbox (SHA-256, macOS sandbox), Read and Crop (Docling, Vision OCR), Clean Store (Clean tables, Dedup, PII, Work split), Dataset Synthesis (SFT text plus 6 vision recipes, Preference, RL), Vet and Judge (c2m vet, 2nd-family judge, KO, EN, FR), and Signed Export (model.sig, Ed25519), followed by an optional dashed arrow to Proxy Eval (c2m proxy, held-out test). A bottom provenance bus links Ingest, Clean Store, and Signed Export through objects/sha256/, page, box, and step trail." src="docs/assets/charts/architecture-light.webp" width="880">
</picture>

<sub>Untouched originals and cropped assets live in <code>objects/sha256/</code>. Lance tables sit in <code>tables/</code> behind DuckDB SQL views, and full-text search sits in <code>index/</code>.</sub>

On macOS, Docling parses all 16 formats inside a sandbox. Supported inputs are PDF (digital and scanned), EPUB, `DOCX`, `PPTX`, `XLSX`, `ODT`, `ODP`, `ODS`, `HTML`, Markdown, plain text, LaTeX, `PNG`, `JPEG`, `TIFF`, and `WebP`. Hard scans go to PaddleOCR-VL and GLM-OCR.

Gemma 4 and Qwen4 write and grade datasets on Apple Silicon MLX or a rented Linux GPU pod. Seven text recipes run out of the box. Six vision recipes are built in and ready to turn on in `c2m.toml`.

## Follow one number

Every exported row keeps its source SHA-256 hash, its exact spot in that file, and every step and model that touched it. On a PDF or raster scan, you get the page and bounding box. On an ebook, web page, or office doc, you get the paragraph, figure, or table.

Run `c2m show ID` for one row, or `c2m show -i` to browse rows beside their source page and crop. Here is one number moving from a scanned Korean page into a signed export.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/charts/story-dark.png">
  <img alt="One number tracked from page 14 of a scanned Korean rose guide, where the 2019 cultivated area is 247 hectares. c2m parses the table and keeps its file hash, page, box, and step history. A training question from the same guide cites its glossary entry on page 301. The research export of 3 November 2026 holding it is signed and verifies." src="docs/assets/charts/story-light.png" width="880">
</picture>

## What you get

Each export lands in one clean folder you can hand straight to a trainer.

```text
exports/research/765e2d3f08f89a2b/
├── assets/                cropped figures and page images (included for vision exports)
├── data/                  clean text from each file, plus synthetic lessons written from it
├── sft/                   questions and answers (text and vision)
├── preference/            a stronger answer paired against a weaker one
├── rl/                    tasks with an automatic checker that scores each reply
├── variants/              rewritten task forms for testing
├── questions/             questions written by a second model for testing (optional)
├── README.md              plain summary of what is inside
├── croissant.json         machine-readable metadata for automated tools
├── disclosure.json        where the data came from and how it was built
├── decontamination.json   proof that training text and images were checked for test leaks
├── manifest.json          every file with its size and SHA-256 hash
└── model.sig              your ECDSA P-256 signature over the whole folder
```

That tree comes from a real export, with `assets/` added when vision rows ship. On the 6 November 2026 text benchmark, 12 files in Korean, English, and French became 3,159 passages, 24,033 Q&A pairs, 3,623 preference pairs, and 10,105 checked tasks. Vision exports pack directly for `mlx-vlm`, `trl`, `verl`, and `openai`, and screen both text and images for test leaks before signing.

## Run it

Needs Python 3.13+ and `uv` (`sidecar/` projects target Python 3.13). macOS requires Apple Silicon (`arm64`). Linux requires glibc 2.35 or newer (Ubuntu 22.04+ or Debian 12+) for `--extra cpu` and `--extra cuda`, and `x86_64` for `sidecar/paddle`.

```bash
uv sync --frozen                    # Mac default (Linux CPU: --extra cpu, NVIDIA GPU: --extra cuda)
source .venv/bin/activate           # puts c2m on your path
mkdir ~/c2m-workspace && cd ~/c2m-workspace
c2m make ~/Downloads                # creates a workspace here and builds a signed export
```

Optional extras: add `--extra spans` for the LettuceDetect span checker, or `--extra vlm` for vision `c2m proxy` training (on Linux, pair `--extra vlm` with `--extra cuda` or `--extra cpu`).

If your generator is not running yet, `c2m` stops and tells you what is missing. Start the model, run the same command again, and it picks right back up. Use `c2m doctor` to check your setup, `c2m status` for progress, or `c2m show -i` to inspect rows as they land.

<details>
<summary><b>Starting the models</b></summary>

**Mac (MLX).** Run `sidecar/serve.sh` to start `paddleocr-vl` (`:8002`) and `glm-ocr` (`:8001`). Set `C2M_SERVE_DESCRIBER=1` (or run `sidecar/serve.sh describer`) to start `describer` (`:8003`). Pass one name to start a `:8080` server: `sidecar/serve.sh teacher` for `[generator]` (`gemma-4-26B-A4B-it-qat-4bit`) or `sidecar/serve.sh judge` for `[judge]` (`Qwen4-35B-A3B-4bit`). Qwen4 on macOS runs through `sidecar/serve.sh` (`mlx-vlm`), not `mlx_lm.server`. For text-only runs with a sharded text model on Apple Silicon, `mlx_lm.server --model MODEL` also works; use `sidecar/serve.sh` for multimodal models or single-shard repositories. To let `c2m` start and stop servers automatically from any workspace directory, uncomment `serve` under `[generator]`, `[judge]`, `[readers.*]`, or `[figures.describer]` in `c2m.toml`. `c2m` resolves `sidecar/serve.sh` from this checkout with no manual path edits and passes your configured `model` through the matching `C2M_*_MODEL` variable. Set `C2M_SIDECAR_DIR` to point at another sidecar folder.

**Memory and smaller Mac presets.** Default Mac models need about 24 GB of unified memory for one `:8080` model at a time, or 48 GB+ when OCR sidecars or `describer` stay resident alongside it. On a 16 GB Mac, set `[generator] model` to a smaller sharded MLX model such as `mlx-community/Qwen3-4B-Instruct-2507-4bit` or `mlx-community/gemma-4-e4b-it-4bit`. A small Qwen `[generator]` works directly with the `quick` profile; for judged runs (`c2m judge` or `--profile research`), keep `[judge]` in a different model family.

**Sidecar environment variables.** `sidecar/serve.sh` reads `C2M_SIDECAR_DIR`, `C2M_SIDECAR_HOST`, `C2M_SIDECAR_BACKEND` (`mlx` or `vllm`), `C2M_SERVE_DESCRIBER=1`, `C2M_TEACHER_MODEL`, `C2M_JUDGE_MODEL`, `C2M_DESCRIBER_MODEL`, `C2M_PADDLE_MODEL`, `C2M_GLM_MODEL`, `C2M_TEACHER_TEXT_ONLY=1`, `C2M_JUDGE_TEXT_ONLY=1`, `C2M_PADDLE_CONCURRENCY`, and `C2M_{PADDLE,GLM,DESCRIBER,TEACHER,JUDGE}_GPU_MEMORY`.

**Linux GPU host or pod (RunPod).** Workspaces initialized on Linux (`c2m init` or `c2m make`) write Linux vLLM model defaults (`Qwen/Qwen4-35B-A3B-FP8` for generator and describer, `google/gemma-4-26B-A4B-it` for judge, `zai-org/GLM-OCR` for GLM-OCR), set `[sandbox] enabled = false`, and configure a cross-family `[proxy]` student in `c2m.toml` automatically. Run `sidecar/serve.sh teacher` or `sidecar/serve.sh judge`, or uncomment `serve` in `c2m.toml`. Moving an existing macOS workspace onto Linux? Copy `sidecar/c2m.linux.toml` into it as `c2m.linux.toml`. That overlay disables `[sandbox]` and `[figures]`, configures cross-family `[proxy]` and non-MLX `[decontamination.embedding]` defaults, and loads Linux vLLM defaults. When launching a pod from macOS, Mac defaults use Gemma 4 for `[generator]` and Qwen4 for `[judge]`, while Linux vLLM swaps them. Set the Linux vLLM `model` and pinned `revision` in `c2m.toml`, and update both `[generator]` and `[judge]` for judged runs so they stay in different model families, then run a pod job.

```bash
uv run python -m scripts.serve_model run \
  --role generator \
  --workspace ~/c2m-workspace \
  --then "uv run c2m synthesize"
```

Use `plan` instead of `run` to preview GPU picks and cost before booting a pod.

**Vision recipes and vision proxy.** Seven text recipes run by default. Six vision recipes (`interleaved_qa`, `cross_modal_bridge`, `visual_solve`, `figure_to_code`, `visual_ground`, `contrastive_abstain`) are ready to turn on in `c2m.toml`. Serve `[generator]` with `sidecar/serve.sh teacher` (not text-only `mlx_lm.server`, which rejects Gemma 4 image inputs). Uncomment the vision recipes, add them to `[exports.quick]` (for `c2m make`) or pass `--profile research`, optionally add `"visual_necessary"` and `"prose_necessary"` under `[vet] checks`, and set `trainer = "mlx-vlm"` under `[exports.<profile>]` for MLX-VLM training exports. For figure descriptions and chart extraction, set `enabled = true` under `[figures]`, uncomment `serve` under `[figures.describer]`, and enable `[readers.paddleocr-vl]` (or set `reader = ""` under `[figures]` for descriptions only). For `c2m proxy` on a vision export, run `uv sync --frozen --extra vlm` (add `--extra cuda` or `--extra cpu` on Linux) and set a VLM student under `[proxy] model` (the default `Qwen3-4B-Instruct-2507-4bit` is text-only).

</details>

<details>
<summary><b>Terminal deck controls</b></summary>

- **Full deck.** On by default on terminals at least 140x40. `c2m make` runs Act 1 checks, the 17-track Cassette Deck, and `c2m show -i` in one session.
- **Less chrome.** Set `C2M_DECK=compact` for a compact bar, or `C2M_DECK=plain` (or `off`) for plain text. Set `C2M_OPENING=off` to skip the boot animation, or pass `--no-show` to skip the row browser while keeping `v` verify available on interactive terminals. Piping stdout skips the settled wait automatically.
- **Inline graphics.** Kitty, Ghostty, iTerm2, and WezTerm draw pages and crops inline. Multiplexers like tmux and other terminals draw Unicode wireframes.
- **Keys.** On the finished deck, press `i` to inspect rows, `v` to open the Verify and Audit console when an export exists, or `q` to quit. In `c2m show -i`, use `j` and `k` to move between rows, `i` to toggle inline images, `e` for HTML inspection, and `v` to jump to the Verify and Audit console. Press `b` to return to the deck when launched from `c2m make`, or `q` to quit.

</details>

<details>
<summary><b>Picking an export profile</b></summary>

- `quick` is the default for `c2m make`. It takes unmarked files and skips the judge. Keep it private.
- `research` is also private and turns on the second-model judge.
- `public` ships only files marked public domain or openly licensed with `c2m rights set`.

</details>

<details>
<summary><b>Command reference</b></summary>

Global flags accepted before any subcommand: `-w, --workspace PATH` (target a workspace outside the current folder) and `--no-sandbox` (parse without macOS Seatbelt).

| Stage | Command | What it does |
| --- | --- | --- |
| Start | `c2m init [DIR]` | Create a workspace, config, store, and empty tables |
| Start | `c2m make [FOLDERS]` | Run the full path through a signed, verified export |
| Start | `c2m ingest [PATHS]` | Hash, store, sniff, and triage raw files |
| Start | `c2m run [--until STAGE] [--only STAGE]` | Run parse, curate, and index stages, or stop at or isolate one stage |
| Start | `c2m status` | Print counts, `--failures`, `--throughput`, `--corpus`, `--synthesis`, `--vet`, `--judge`, `--metadata`, or `--check` |
| Start | `c2m doctor` | Check hardware, workspace, readers, generator, and optional services |
| Start | `c2m opening [--still]` | Play the opening animation, or print it at rest with `--still` |
| Inspect | `c2m show -i` or `c2m show ID` | Browse rows in Signal Deck beside source scans and crops |
| Inspect | `c2m inspect DOC [PAGE] [--open]` | Write an HTML page or document view with element boxes |
| Inspect | `c2m search QUERY [-k N]` | Full-text search over clean passages |
| Inspect | `c2m sql QUERY` | Run DuckDB SQL on `t_*` tables and `current_*` views |
| Write | `c2m synthesize` | Cut passages and generate rows for enabled recipes |
| Write | `c2m vet` | Drop trivial pairs and check evidence, visual, and prose necessity |
| Write | `c2m questions` | Have a second model family write held-out test questions |
| Write | `c2m judge` | Grade Q&A pairs against evidence with another model family |
| Write | `c2m calibrate` | Label pairs yourself so `c2m` can score the judge against you |
| Write | `c2m quality` (`label`, `train`, `classifiers`) | Score chunks and train a local 0 to 5 quality classifier |
| Export | `c2m keygen` | Create your ECDSA P-256 signing key pair once |
| Export | `c2m export PROFILE` | Write Parquet shards, cards, leak report, manifest, and signature |
| Export | `c2m verify EXPORT_DIR [--public-key KEY] [--deck/--plain]` | Check every file hash and ECDSA P-256 signature (works standalone outside a workspace) |
| Export | `c2m proxy EXPORT [OTHER]` | Tune a small student on `sft/` and score it on held-out works |
| Export | `c2m proxy-arms FIG CAP PAGE` | Compare figure-crop, caption-only, and full-page vision exports |
| Export | `c2m serve-embeddings` | Serve `[decontamination.embedding]` with MLX on Apple Silicon or Linux (`--extra cuda` or `--extra cpu`); enable `enabled = true` in `c2m.toml` |
| Govern | `c2m rights set DOC --status STATUS --evidence WHY` | Set legal status, license, and required evidence on a file |
| Govern | `c2m sensitivity set DOC --level LEVEL --note WHY` | Mark a file `public`, `personal`, or `private` with a reason |
| Govern | `c2m review` (`list`, `resolve`) | List OCR disagreements and pick the winning page reading |
| Govern | `c2m metadata` (`describe`, `set`, `write`, `restore`) | Look up or edit document metadata, rewrite inbox PDFs, or restore originals |
| Govern | `c2m maintain` | Compact Lance tables, prune versions older than 7 days, and update search |

</details>

## Where it stands

Honest snapshot as of 28 December 2026.

- **Works end to end on macOS and Linux.** Every stage from ingest through signed export and inspection runs with crash-safe resume across all 16 formats. The Four-Act Cassette Deck and Signal Deck terminal view runs live with inline previews, raster scan previews (`PNG`, `JPEG`, `TIFF`, `WebP`), and Unicode wireframes. Seven text recipes run out of the box, and six vision recipes are ready in `c2m.toml`. Vetting (`c2m vet`), cross-family judging (`c2m judge`), and signed exports for `mlx-vlm`, `trl`, `verl`, and `openai` with text and image leak checks all work today. Verified across Korean, English, and French on Apple Silicon (M3 Max) and end to end on Ubuntu 24.04 NVIDIA RTX 4090 (all 30 raw files, 2,811 PDF pages, 6,878 extracted assets, 6.55M characters, signed export, and verified manifest), as well as on RunPod GPU pods with Gemma 4 and Qwen4 for writing, vetting, and grading.
- **No OS sandbox on Linux.** The parser sandbox uses macOS Seatbelt. New Linux workspaces disable it explicitly in `c2m.toml` (`[sandbox] enabled = false`), and `c2m doctor` reports an unconfined-workers warning.
- **Still needs a human.** Tell `c2m.toml` how to start your models. Set rights with `c2m rights set` before publishing anything. Resolve OCR ties with `c2m review`. Before the judge can filter an export, label at least 200 pairs overall and 50 per language with `c2m calibrate`. A language passes calibration when both support and correctness reach 0.6 kappa, or 0.7 AC1 when human labels are heavily skewed. The judge must also catch at least 70% of your rejects across 20 bad pairs in that language, with order bias at 0.1 or below. Every other check runs on its own.

## In this repository

| Path | What it holds |
| --- | --- |
| `src/chaos_to_model/` | Engine, pipeline stages, local store, synthesis, export, Cassette Deck TUI, and `c2m` CLI |
| `tests/` | Unit and integration tests |
| `sidecar/` | Model server script (`serve.sh` for OCR, describer, teacher, and judge on MLX or vLLM), Linux GPU overlay (`c2m.linux.toml`), PaddleOCR-VL reader, vLLM project, and optional SearXNG helper |
| `scripts/` | RunPod GPU pod launchers (`serve_model.py`, `pod_launch.py`), plus license and security advisory audits |
| `docs/assets/` | Hero images, live terminal recording, and dark and light visualizations on this page |

To hack on the engine:

```bash
uv sync --frozen
make check           # format check, lint, strict types, import rules, tests
make fmt             # format and autofix with ruff
make test-docling    # slower tests that run the real Docling parser
make test-server     # integration tests against live model servers
make audit           # dependency license audit
make advisories      # security advisory audit
```

---

<sub>Licensed under Apache-2.0 (see <a href="LICENSE">LICENSE</a>). Each sidecar and model keeps its own license. Icons embedded inside the flattened architecture diagram are third-party Magnific assets excluded from the Apache-2.0 license. Rose guide pages come from the Rural Development Administration (농촌진흥청) 농업기술길잡이 series. The page at the top and in the live recording is page 1 of <i>Contes pour les bibliophiles</i> by Octave Uzanne and Albert Robida (Paris, 1895, Project Gutenberg <code>pg61239</code>), as c2m read it. The boxes are regions c2m found on the scan, the tag shows the page and box recorded for the heading with 1789, and the export holding that row is signed and verifies. The public overview, with the benchmark report and films, lives at <a href="https://github.com/heavyblanketpizza/chaos-to-model-overview">chaos-to-model-overview</a>.</sub>
