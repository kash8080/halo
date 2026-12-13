# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal (every GPU and CPU job ran on Modal; the writeup's "Platforms used" section says what and how much)
- Writeup: https://huggingface.co/spaces/kash8080/inkling-2-mini-sheet-repair-writeup
- Post on X: https://x.com/kash8080/status/2132164766684901420
- Team lead: @kash8080
- Branch of the public fork that holds the final code: work

## What changed and why

Inkling 2 Mini gets a spreadsheet with at most one broken formula and three tools: inspect cells, write a formula, finish. The grader recalculates the workbook under its own inputs and three hidden input changes, so only a live formula with the right logic passes, and a clean workbook passes only if left alone. Training rows are the model's own passing episodes on training workbooks, sampled from stock Mini and from a first-round adapter, kept only when every turn re-renders to the sampled token IDs. Halo SFT trains a rank-16 LoRA on the attention projections with the experts frozen, one H200, loss on the last assistant turn of each row. All code is new files under `spreadsheets/` and `tests/cpu/spreadsheets/`; Halo itself is unchanged.

## Result

Base Mini repairs 129 of 288 final workbook runs and the adapted model 174 (96 workbooks × inference seeds 307, 311, 313; training seed 211). The gain is +15.6 points, 95% interval +8.7 to +22.9, bootstrapping workbooks with their three seeds together. Conditions are in `result.conditions`.

| Point | Base | Adapted |
|---|---:|---:|
| Seeds 307 / 311 / 313, of 96 | 43 / 48 / 38 | 58 / 59 / 57 |
| Anchor / cross-sheet / monthly / range / sign defects, of 48 | 23 / 27 / 16 / 26 / 23 | 32 / 32 / 20 / 34 / 28 |
| Clean workbooks left correct, of 48 | 14 | 28 |
| Wrong repairs, of 288 | 32 | 58 |
| Writes to clean workbooks, of 48 | 9 | 11 |
| Sealed general suite, of 256 | 151 | 154 |
| IFEval / MMLU-Pro / GSM8K / BFCL v3, of 64 | 26 / 35 / 61 / 29 | 28 / 36 / 60 / 30 |
| Rehearsal, fresh generation seed 109, inference seed 307, of 96 | 33 | 48 |
| Rehearsal, same, model retrained by the command below, of 96 | 33 | 57 |
| Rehearsal, sealed general suite rerun, of 256 | 149 | 158 |

## How to reproduce

Use the Halo release for competition base `f46dfdbb`. Train in the Halo 1.3.1 Hopper image from the checkout root, on one H200:

```bash
python -m spreadsheets.train --out /tmp/halo-mini-repair
```

It takes 62 minutes on one H200. It downloads the pinned release and the released rows, refuses rows whose SHA-256 differs, trains with `spreadsheets/configs/mini-repair-lora.yaml`, merges the last adapter into the release and verifies every tensor. The servable model is `/tmp/halo-mini-repair/model`. A rehearsal run of this command reproduced the released adapter bit for bit.

Score a model in the Halo Inkling 2 vLLM image (`vllm-0.34.0rc1.dev1133-1.3.1`) from the checkout root, once per inference seed and model:

```bash
python3 -m spreadsheets.evaluate --model thinkingmachines/Inkling-2-Mini --seed 307 --out /tmp/eval/base-307
python3 -m spreadsheets.paired --split final --first 0 --base /tmp/eval/base-307 /tmp/eval/base-311 /tmp/eval/base-313 --new /tmp/eval/tuned-307 /tmp/eval/tuned-311 /tmp/eval/tuned-313
```

`--generation-seed` picks the final workbooks: 107 is the reported set, and any other seed except 103 (training and development) gives fresh ones, screened against every recorded training, development and timing workbook before any model call. The first run installs pinned client libraries under `/tmp/halo-spreadsheets`. Outputs stay outside the checkout and nothing is logged to a service.

## What it builds on

- Halo and the Inkling 2 Mini release, Apache-2.0.
- `tml-renderers` 0.5.1 to render and parse Inkling 2 turns, `formulas` 1.3.4 and `openpyxl` 3.1.5 for independent recalculation checks.
- Sealed general items from MMLU-Pro, GSM8K, BFCL v3 and IFEval, scored with Google's strict IFEval checker; revisions and licenses in `spreadsheets/general_sources.json`.

## Limits

- Reruns vary. vLLM sampling is not reproducible across runs: the released and the retrained model have identical weights and scored 48 and 57 of 96 on the same fresh workbooks and seed.
- One task family. The final template differs from training and development, but fresh seeds change numbers, layouts and defects, not the template.
- Wrong repairs rose because the adapted model finishes far more episodes. Most of its wrong edits, and most writes to clean workbooks, rewrite a correct `+` to `-` on a fee sheet that stores fees as negative numbers. Base Mini makes the same mistake.
- The checkpoint was chosen by the participant after the development screen, though it missed the rule set beforehand.
- The general suite is a weak regression probe. Greedy decoding on vLLM is not bit-reproducible across runs: the rehearsal rerun moved both models by a few items. Both models score 1 of 32 on BFCL multiple, and about a quarter of items hit the 1,024-token cap.
- No external spreadsheet benchmark was run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kash8080, 2026-12-13
