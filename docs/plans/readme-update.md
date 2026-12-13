# Plan: rewrite README.md before merging mac-port

## Why

`README.md` is the page GitHub shows under the file list. It is still NVIDIA's
text, copied word for word, and it no longer describes this repo:

- **It speaks as NVIDIA.** The heading is "NVIDIA Developer Example" with
  NVIDIA's logo. The terms say "not accepting contributions" and point to
  NVIDIA's security page. This repo is not a GitHub fork (`isFork: false`), so
  nothing else on the page tells a visitor where the code came from or who runs
  it now.
- **It makes a claim our results contradict.** It says the embeddings show
  "clear lift over hand-crafted feature baselines". The three evaluations in
  `docs/results/` show this benchmark can't measure that.
- **It describes a model that doesn't work.** It presents the shipped
  checkpoint as the trained model. That checkpoint copies its input, with 0.8%
  next-token accuracy.
- **It leaves out most of the repo.** There is nothing about the Mac path, the
  two bug fixes, `scripts/`, `tests/`, `docs/results/` or `docs/plans/`. All of
  that is only in `README_MAC.md`, which visitors won't open unless the README
  sends them there.
- **It links to the upstream repo for its own diagram.** The image URL points to
  `NVIDIA-AI-Blueprints/.../assets/architecture_diagram.png` even though the
  file is in `assets/` here.

## Goal

Someone landing on the repo should learn four things in the first screen: what
this is, how it differs from NVIDIA's original, what we found, and how to run
it on a Mac or on an NVIDIA GPU. Upstream credit and the Apache 2.0 terms stay
clear and accurate.

## Proposed structure for the new README.md

1. **Title and one-paragraph summary.** Something like "Transaction Foundation
   Model: Apple Silicon port and evaluation". Directly under it, a sentence
   saying the repo is based on NVIDIA's
   [transaction-foundation-model](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model)
   developer example (Apache 2.0) and is not maintained by or affiliated with
   NVIDIA. Remove the NVIDIA logo.
2. **What's different from upstream.** A short table:
   - runs on Apple Silicon with automatic fallback to pandas, NumPy and MPS,
     while the CUDA, RAPIDS and NeMo path is unchanged
   - label-shift bug found (the shipped model copies its input) and fixed in the
     Mac trainer
   - `MONTH_12`/`CARD_0` token id collision fixed, with a test
   - two full 7-hour training runs on a Mac
   - three extra fraud evaluations with scripts and write-ups
   - a class explainer page
3. **Key results.** The three-model table from `README_MAC.md`: validation
   loss, next-token accuracy, embeddings-only AUC/AP over 10 seeds. Follow it
   with one plain paragraph on the benchmark caveat, linking the three files in
   `docs/results/`. This replaces the "clear lift" sentence. Every number is
   checked against the JSON in `docs/results/`, not copied from memory.
4. **Quickstart**, in two parts:
   - **Mac:** setup plus the papermill loop and timings, moved from
     `README_MAC.md`.
   - **NVIDIA GPU:** the original NeMo container steps, cut down to one block,
     not repeated under both "Quickstart" and "Deployment" as they are now. Add
     a warning that the NeMo training path still has the label-shift bug.
5. **Notebooks.** Keep the 01–05 table. Fix the row for 05 so it no longer
   implies lift.
6. **Repo map.** One line each for `src/`, `scripts/` (Mac trainer and the four
   evaluation scripts), `tests/`, `configs/`, `docs/results/`, `docs/plans/`,
   `docs/class-explainer.html` and `notebook_output/`.
7. **Reproducing the evaluations.** The exact commands for
   `eval_embedding_robustness.py`, `extract_history_embeddings.py`,
   `eval_history.py` and `eval_full.py`, in order, with rough run times.
8. **Known issues.** Moved from `README_MAC.md`:
   - shipped checkpoint copies its input
   - old-vocab checkpoints need commit `148aa2d` or earlier
   - XGBoost CPU vs GPU variance
   - merchant hashing parity with cuDF
   - notebook 04 padding to 16 tokens
9. **Model architecture.** Keep the table unchanged; it is still accurate.
10. **Software components.** Shorten NVIDIA's two lists to one, and add the
    Mac-only packages (umap-learn, papermill, uv).
11. **Credits, license and data.**
    - Upstream attribution.
    - Apache 2.0 with a link to `LICENSE`, and a note that changed files are
      marked as modified, as section 4(b) of the license asks.
    - TabFormer dataset source and its own terms.
12. **Contributing and security.** Replace NVIDIA's lines with this repo's own:
    issues and PRs welcome, or whatever you prefer. Report upstream bugs to
    NVIDIA's repo, and send security issues to this repo's owner, not NVIDIA's
    portal.

## What happens to README_MAC.md

Recommended: **fold it into README.md and delete it.** Keeping both means two
copies of the results table that will drift apart. Before deleting it, update
the two plan files that link to it (`docs/plans/mac-port.md` and
`docs/plans/embedding-robustness-eval.md`), and the PR #1 description, which
also links to it.

The alternative is to keep it as the detailed Mac guide and have README.md link
to it. The drift risk then stays.

## Decisions needed from you

1. **Title and framing.** Should it be "Apple Silicon port and evaluation", or
   framed as teaching material for the class?
2. **Contributions.** Open to issues and PRs, or keep it closed?
3. **Class explainer link.** GitHub won't render `docs/class-explainer.html`.
   The options:
   - enable GitHub Pages for `docs/`
   - share the claude.ai artifact, which is private right now; only you can
     change that
   - just link the file
4. **README_MAC.md.** Fold it in and delete it (recommended), or keep it?
5. **Repo sidebar.** The GitHub "About" description is empty. Should I set a
   one-line description and topics with `gh repo edit`? That changes the live
   repo page.

## Steps

1. Write the new README.md on `mac-port` using the structure above.
2. Cross-check every number and command against `docs/results/*.json`,
   `scripts/*.py --help` and the run logs. Check every relative link resolves to
   a file in the repo, and every external link returns 200.
3. Render it with `gh api markdown` (or a GitHub preview) and read it once
   through as a visitor would.
4. Handle README_MAC.md as decided, and fix the links that point to it.
5. Commit as one change on `mac-port` so it ships with PR #1. Update the PR
   description's file list.
6. Optional, only if approved: set the repo description and topics.

Merging stays your call.
