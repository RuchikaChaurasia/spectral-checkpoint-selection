# Project overview: what we did, why, and how

Group 9 (Disha Rawat, Ruchika Chaurasia, Sadaf Fatima Syeda, Shruti Naik), Deep Learning term project, SJSU MSADI, fall 2026.
Read this first if you open the project after a long break. It points to the file that holds every detail.

## 1. In one paragraph

We asked whether a pre-specified WeightWatcher rule ("Rule W") can pick a better ResNet-18 checkpoint than standard
validation-loss early stopping when a model trained on Office-Home **Product** images is tested on **Real World**
photos, without using any Real World image to choose. **Answer so far: no.** Rule W never triggered: the mean
WeightWatcher alpha stayed between 3.33 and 4.30 in every epoch of all 12 fine-tuning runs, never reaching the 2.0
threshold, so Rule W always returned epoch 30. Validation-loss selection beat that epoch-30 checkpoint by up to
0.04 macro-F1 at the 50% and 100% label budgets, and a frozen-backbone linear probe beat full fine-tuning at every
budget. We report this as a negative result.

## 2. Why we did it this way

| Choice | Reason |
|---|---|
| Train on Product only, test on Real World | A large visual domain shift (catalogue photos on plain backgrounds against cluttered everyday scenes) |
| Rule written down before any Real World image was scored | So the comparison cannot be tuned on the test domain |
| All selections frozen in one file and tagged `selections-frozen` | The evaluation code refuses to run unless the tag exists and the file is unchanged |
| 4 label budgets x 3 training seeds | Shows whether the result depends on how much labelled data there is, and how much runs vary |
| Linear probe as an extra reference | Shows how far the pretrained features alone go |
| Macro-F1 over 65 classes, bootstrap over Real World images | Classes are imbalanced; the bootstrap measures test-set sampling uncertainty, the seeds measure training variability |
| Rule W kept as the primary rule even though it never fires | Changing the rule after seeing the alpha curves would be tuning; extra rules would be exploratory only |

## 3. What happened, in order

| Date (2026) | Step | Where to read more |
|---|---|---|
| Oct 25 | Proposal submitted | Project proposal (Claude Docs) |
| Nov 6 | Roles revised | `docs/decisions.md`, progress report Section 6 |
| Nov 7 | Data audit, fixed split, nested label budgets, learning-rate pilot, all 24 training runs done (about 45 GPU-minutes on a Colab A100) | `notebooks/dataset_card.md`, `notebooks/disha_runbook.md`, `docs/reproduction.md` sections 1 and 2 |
| Nov 26 | WeightWatcher alpha for 360 checkpoints; all selections frozen; git tag `selections-frozen` (commit `8c9a7ef`) | `docs/spectral_notes.md`, `docs/runbook_ruchika.md` |
| Nov 26 | Real World and Product-test scoring of the frozen selections; tables and figures | `results/tables/`, `results/figures/` |
| Nov 27 | Independent re-runs of the tables, the freeze and ablation 2; dataset card; responsible-use note | `docs/reproduction.md` sections 3 and 4, `docs/responsible_use.md` |
| Nov 28 | Evaluation pull request merged: Rule W versus validation-loss fixes and breaks, six qualitative examples, inference latency profile | `results/tables/rule_w_vs_val_loss_summary.csv`, `error_examples_100.csv`, `inference_profile.csv` |
| Nov 29 | Progress report due (Canvas) | Progress report (Claude Docs) |

## 4. How to reproduce, step by step

The commands and their order are in `README.md` section 3. In short: scripts `01` to `04` (data, training, owner Disha),
`05` and `06` (alpha logs and freeze, owner Ruchika), `07` (Real World scoring, needs a GPU), `08` (all tables and
figures from the saved predictions, CPU, about one minute). We re-ran step 8 from a clean checkout and every table was
byte-identical to the committed one.

## 5. Results at a glance

Real World macro-F1, mean over 3 seeds (full table with standard deviations: `results/tables/main_comparison.md`).

| Label budget | Linear probe | Fine-tuning, validation-loss epoch | Fine-tuning, Rule W (= epoch 30) |
|---|---|---|---|
| 10% | 0.513 | 0.353 | 0.354 |
| 25% | 0.595 | 0.474 | 0.468 |
| 50% | 0.625 | 0.532 | 0.497 |
| 100% | 0.632 | 0.559 | 0.519 |

- Rule W never fires, so both ablations (layer scope, patience 1/2/3) give identical selections.
- Prediction level: from 25% budget on, Rule W breaks more predictions than it fixes (100%: 824 fixes, 1,336 breaks, pooled over 3 seeds).
- Alpha shows no consistent link to Real World F1 across epochs (within-run Spearman from -0.37 to 0.58, mean near 0).
- The best epoch in hindsight (5 to 10 at 100% budget) needs Real World labels, so it is not a usable rule.
- Main failure modes: look-alike objects (Bottle as Soda, Postit_Notes as Folder), and classes whose Product pictures look least like their Real World photos.

## 6. Where things live

| Kind of file | Home | Notes |
|---|---|---|
| Code, configs, small results (CSV, PNG, JSON), docs | This git repository | `results/` holds summaries only |
| Checkpoints (about 17 GB), run archives, report drafts, anything large | The team's shared Google Drive folder | Link in `README.md` section 4 |
| Prose deliverables (proposal, work plan, progress report) | Claude Docs | Links are in the project notes |

Never in git: images or dataset files, checkpoints, notebooks with photo outputs, anything with a sharing key.

## 7. How we checked our work

- The evaluation code reproduces the training logs' Product validation accuracy and macro-F1 exactly (8 of 8 checks, 4 checkpoints), re-checked independently by a second member.
- Every macro-F1 was recomputed with scikit-learn from the saved predictions (maximum difference 0).
- Rule W was implemented twice independently; the versions agree on 60,000 random alpha series and on all 36 run-and-patience cases.
- Ablation 2 was re-scored by another member: 36 of 36 selections match the frozen file, F1 within 0.0001.
- The data split was reproduced on Kaggle from a clean checkout; the tables and the freeze were re-run from a fresh clone in Colab.
- Unit tests: `python -m pytest -q` (the evaluation tests need PyTorch).

## 8. Limitations and open points

- Rule W was not tested in a setting where it fires; our result concerns the 2.0 threshold with this model and training length only.
- One architecture, one main domain shift, three seeds; we report spread, not significance.
- The linear-probe learning rate (1e-3) was not tuned; the fine-tuning rate came from a two-value pilot.
- Label noise: 10 Product groups (22 images) carry the same picture under two classes; labels were left unchanged.
- Training used Colab A100 (probably a paid tier); latency was profiled on a T4.
- `requirements.txt` pins versions from the Kaggle check; the training runs used newer Colab versions.

## 9. Who did what

Disha: data and training. Ruchika: spectral analysis, selection, freeze, scoring, tables, report merging. Shruti: evaluation
review, error analysis, compute profile. Sadaf: reproduction, documentation, ablation 2. AI assistance is recorded per member in
`docs/ai_disclosure.md`. Every decision or deviation, with the date and whether Real World results had been seen, is in
`docs/decisions.md`.

## 10. File map

| Path | What it is |
|---|---|
| `README.md` | Setup, data access, reproduction commands, layout |
| `CONTRIBUTING.md` | Branch, review and freeze rules |
| `docs/decisions.md` | Dated log of decisions and deviations |
| `docs/reproduction.md` | Who re-ran what, commands, results |
| `docs/spectral_notes.md`, `docs/runbook_ruchika.md` | WeightWatcher settings and the run order (the runbook is a historical record of how the freeze was done) |
| `docs/responsible_use.md`, `docs/ablation2_results.md`, `docs/review_data_code.md` | Report text and the data-code review |
| `docs/ai_disclosure.md` | AI tools used by each member and how output was checked |
| `notebooks/dataset_card.md`, `notebooks/disha_runbook.md` | Data facts and the data-and-training runbook |
| `notebooks/Group9_Colab.ipynb`, `notebooks/colab_runner.ipynb` | Disha's data and training notebook (two versions; clear outputs before committing) |
| `notebooks/Group9_Dataset_Card.ipynb` | Disha's dataset-card review; it shows images when run, so never commit it with outputs |
| `notebooks/ruchika_colab.ipynb` | Ruchika's Colab steps: collect run logs for the freeze, then score Real World |
| `configs/` | `base.yaml` (all settings), `spectral.yaml`, `lr_choice.json`, split manifests |
| `src/data`, `src/train`, `src/spectral`, `src/eval`, `src/extras` | Code by stage |
| `results/selections/frozen_selections.json` | The frozen selections (tag `selections-frozen`) |
| `results/predictions/` | Label and prediction CSVs for scored checkpoints |
| `results/tables/`, `results/figures/` | Every table and figure in the reports |
| `tests/` | Unit tests |
