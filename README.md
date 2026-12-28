# ENCORE

Code for the article "Model Updates Rehearsed Before Deployment Take Effect From the First LoRaWAN Packet" by Minhyeok Lee, School of Electrical and Electronics Engineering, Chung-Ang University, Seoul, Republic of Korea.

A server broadcasts updates of a small sensor classifier over lossy LoRaWAN links. Before deployment, ENCORE (exchangeable neural codes from rehearsal) invents changes from the available data and trains the deployed model together with a linear update decoder. A real update is a table of coefficients that is mixed into 40 packets of 48 bytes, and a node rebuilds its model from any packets that it receives. All models are trained from their initialization by the scripts, and pretrained weights are not needed.

## Contents

```
code/       data preparation, training, compared methods, and experiments
figures/    analysis, tables, and figures; fonts/ contains the typeface of the figures
data/       data sets, prepared arrays, and trained models   (made by the scripts)
results/    result files of the experiments                  (made by the scripts)
```

| File in `code/` | Purpose |
| --- | --- |
| `download_data.sh`, `data_sha256.txt` | download of the data sets and their checksums |
| `prep_data.py`, `prep_kws35.py`, `prep_external.py`, `prep_traces.py` | preparation of the seven sensing tasks and of the measured losses |
| `core.py` | tasks, classifier, random subspaces, packets, ideal erasure codes, evaluation |
| `rehearse.py` | invented changes, update decoder, packets of ENCORE, rehearsal, real update |
| `prepared.py` | prepared model and the other controls without rehearsal |
| `baselines.py` | compared methods outside the random subspaces |
| `run_main.py`, `run_studies.py`, `run_known_statistics.py` | experiments, one result file for each task and seed |
| `list_jobs.py`, `runall.sh` | list of all experiments, and a launcher that runs several at a time |
| `row_statistics.py`, `node_cost.py`, `analyze.py` | statistics of the coefficient table, cost for a node, analysis functions |
| `quick_check.py` | check of the installation without any data set |

## Environment

The results were computed with Python 3.13 and the package versions in `requirements.txt`. The scripts need a POSIX shell with `curl`, about 4 GB of disk space for the data sets, and about 2.5 GB for the prepared arrays and trained models.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python code/quick_check.py
```

`quick_check.py` takes about a minute. It tests the properties of the packets that the article proves and calls each method for a few steps with random signals.

| Variable | Meaning | Default |
| --- | --- | --- |
| `HOLO_DATA` | folder with the data, as an absolute path | `data/` in the root of the repository |
| `HOLO_THREADS` | threads of each process | 1 |

If `HOLO_DATA` is set, this folder also replaces `data` in the commands of step 1 below, and it is the argument of `download_data.sh`.

## Data

`sh code/download_data.sh` places the following files in `data/` and compares them with the checksums. If a source has moved, place the file there by hand under the same name.

| Task | Data set and reference | Files | Source |
| --- | --- | --- | --- |
| Keyword spotting (`kws35`) | Speech Commands v2 (Warden, 2018) | `sc2.tar.gz` | storage.googleapis.com/download.tensorflow.org |
| Moved wearable (`reloc`) | Daily and Sports Activities (Barshan and Yüksek, 2014) | `dsa.zip` | UCI Machine Learning Repository, 256 |
| Insect trap (`insect`) | InsectSound (Chen et al., 2014) in MONSTER (Dempster et al., 2025) | `ins_InsectSound_X.npy`, `ins_InsectSound_y.npy` | huggingface.co/datasets/monster-monash/InsectSound |
| Bearing monitor (`bearing`) | Case Western Reserve University bearing data (Smith and Randall, 2015) | `cwru_train.parquet`, `cwru_test.parquet` | huggingface.co/datasets/alidi/cwru-dataset |
| Activity recognition (`har`) | UCI HAR (Anguita et al., 2013) | `har.zip` | UCI Machine Learning Repository, 240 |
| Ankle to wrist (`mhealth`) | MHEALTH (Banos et al., 2014) | `mhealth.zip` | UCI Machine Learning Repository, 319 |
| Smartwatch (`wisdm`) | WISDM (Weiss et al., 2019) | `wisdm.zip` | UCI Machine Learning Repository, 507 |
| Measured losses | LoED (Bhatia et al., 2020) | `loed.zip` | zenodo.org/records/4121430 |

The preparation writes one file `data/arrays/TASK.npz` for each task, with these arrays:

| Array | Content |
| --- | --- |
| `a0`, `b0` | signals (32-bit floats, segments x channels x samples) and integer labels before deployment |
| `a`, `b` | labeled data after the change, for training and validation; with added classes, they contain all classes |
| `c`, `d` | test data after the change |
| `new`, `names` | numbers of the added classes (empty if a sensor moves), names of all classes |
| `va` | validation segments that the task prescribes, as positions in `a` (only bearing monitor) |

`reloc_own.npz` and `mhealth_own.npz` contain test data of the original sensor position (`X`, `y`). `data/traces.npz` contains the measured losses: `S` with one row of 40 consecutive frames for each block (received or not), `link` with the link of each block, and for each link the reception rate `pdr`, the spreading factor `sf`, the gateway `gw`, and the device `dev`.

## Splits and aggregation

The scripts apply the following conditions without further options.

| Task | Change | Training and validation | Test |
| --- | --- | --- | --- |
| `kws35` | 10 words added to 25 | 80% of the speakers, at most 820 recordings of a word | the other speakers, at most 200 recordings of a word |
| `reloc` | chest to right leg | segments 1 to 45 of each recording | segments 46 to 60 |
| `insect` | both sexes of *Culex stigmatosoma* added | 2400 random recordings of each class | 400 other recordings of each class |
| `bearing` | three outer-race faults added | motor loads 1 and 2 for training, load 0 for validation | load 3 |
| `har` | sitting and standing added | training subjects of the data set | test subjects of the data set |
| `mhealth` | left ankle to right wrist | subjects 1 to 7 | subjects 8 to 10 |
| `wisdm` | dribbling, writing, clapping, and folding clothes added | subjects 1600 to 1640, at most 1200 segments of a class | subjects 1641 to 1650, at most 300 segments of a class |

- **Validation.** One eighth of the training segments, at most 1500, is drawn for each seed. Bearing monitor uses 1500 segments with load 0. All selections use validation data, namely the code lengths, the layers of priority encoding, the version of the classifier layer, and the scale of EDEN.
- **Test.** The accuracy is measured with 2000 random test segments, which are the same for all seeds.
- **Seeds.** The five design tasks (`kws35`, `reloc`, `insect`, `bearing`, `har`) use seeds 0 to 4, and the new tasks (`mhealth`, `wisdm`) use seeds 0 to 2. `list_jobs.py` contains the tasks and seeds of each study.
- **Packet counts.** The accuracy is measured for the 18 packet counts in `KS` of `core.py`. For each count, the test accuracy is the mean over six random packet sets (four for EDEN), and the validation accuracy is the mean over the first three of them. One set is sufficient for coded methods and for 40 packets. Between the measured counts, the accuracy of methods without a code is interpolated linearly, while coded methods change only at their code lengths.
- **Activation.** If the validation accuracy for a packet count does not exceed that of the deployed model, a node with this count keeps the deployed model.
- **Losses.** Each device is represented by its gateway with the highest reception rate. Links with a rate of at least 5% form the fleet (1908 links), and all links have the same weight.
- **Averages.** The mean fleet accuracy is averaged over the links and the 40 slots of a broadcast, and the final fleet accuracy is the one after the last slot. Values are means over the seeds, and the mean of the design tasks gives each task the same weight. Standard deviations use n - 1, and the confidence intervals use differences for the same seed and the t distribution.

## Order of the commands

All commands are given for the root of the repository.

1. Download and prepare the data. The prepared arrays are written to `data/arrays/` and `data/traces.npz`.

   ```sh
   sh code/download_data.sh
   python code/prep_data.py data data/arrays
   python code/prep_kws35.py data data/arrays
   python code/prep_external.py data data/arrays
   python code/prep_traces.py data data
   ```

2. Run the experiments. The last argument of `runall.sh` is the number of processes. The three lists have to be processed in this order, because the studies read results of the main comparison.

   ```sh
   python code/list_jobs.py main > jobs_main.txt
   python code/list_jobs.py studies > jobs_studies.txt
   python code/list_jobs.py known > jobs_known.txt
   sh code/runall.sh jobs_main.txt 4
   sh code/runall.sh jobs_studies.txt 4
   sh code/runall.sh jobs_known.txt 4
   ```

   The lists contain 93, 143, and 12 experiments. Most of them take less than 15 minutes with one thread. A finished experiment is skipped when its command is repeated, and trained models are kept in `data/models/`. A single experiment is started with its group or study, task, and seed, for example `python code/run_main.py encore har 0`.

3. Compute the statistics of the coefficient table and the cost for a node.

   ```sh
   python code/row_statistics.py
   python code/node_cost.py
   ```

4. Collect the results, print the tables, and draw the figures.

   ```sh
   python figures/collect_data.py
   python figures/known_statistics.py
   python figures/print_tables.py
   python figures/make_result_figures.py
   python figures/make_method_figure.py
   ```

## Results

| Output | Location |
| --- | --- |
| Main comparison (`subspace`, `compared`, `encore`) | `results/GROUP_TASK_SEED.json` |
| Additional studies | `results/studies/STUDY_TASK_SEED.json` |
| Standardization with known classes | `results/known/known_TASK_SEED.json` |
| Recovered shares of the rows | `results/rows.json` |
| Values of all figures and tables | `figures/figure_data.json` |
| Tables II and S-IV to S-XVII | printed by `print_tables.py` |
| Table S-II, airtime, and energy | printed by `node_cost.py` |
| Figs. 1 to 6 and S1 | `figures/fig_method.pdf`, `fig_rehearsal.pdf`, `fig_curves.pdf`, `fig_fleet.pdf`, `fig_conditions.pdf`, `fig_tasks.pdf`, `fig_detail.pdf` |

| Item of the article | Experiments |
| --- | --- |
| Table II, Figs. 3, 4, 5(a), and 6(a) to (c), Tables S-IV to S-IX, S-XI, S-XII, S-XIV, S-XV | main comparison and `prepared` |
| Fig. 2(a), Table S-X | main comparison and `rehearsed_40` |
| Fig. 2(b) | `prepared`, `untrained_decoder`, `principal_directions`, `model_only`, `decoder_only` |
| Fig. 2(c) and (d), Table S-XIII | `invented_changes`, `both_kinds`, `other_kind` |
| Fig. 5(b), Table S-XVI | main comparison, `prepared`, `rehearsed_40` |
| Fig. 5(c) to (e) | `packet_size`, `network_size`, `prepared_wide`, `fewer_words` |
| Fig. 6(d) | `decoded_blocks` |
| Fig. S1 | `class_recall`, `row_statistics.py` |
| Section S-II | `one_byte`, `node_cost.py` |
| Section S-VI-A and S-VI-C | `without_l0`, `longer_training`, `packet_design` |
| Section S-VI-F, Table S-XVII | `run_known_statistics.py` |

Each result file contains the accuracy with validation data (`val`) and test data (`test`) for the packet counts in `ks`, and the accuracy of the deployed model that a method starts from (`bases`). The random seeds of the experiments are fixed. Other versions of the packages or other processors can change results in the last digits, and training can amplify such differences.

## Third-party material

- The compared methods were written for this repository after their articles: DPU (Qu et al., 2022), LoRA (Hu et al., 2022), training with packet losses (Itahara et al., 2022), random subspaces (Li et al., 2018; Aghajanyan et al., 2021), P2U (Afrabandpey and Rezazadegan Tavakoli, 2025), FHDnn (Chandrasekaran et al., 2022), TinyTL (Cai et al., 2020), EDEN (Vargaftik et al., 2022), and priority encoding transmission (Albanese et al., 1996).
- `figures/fonts/` contains four styles of the typeface Inter, Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter) as stated in the font files, with outlines converted to the TrueType format, under the SIL Open Font License 1.1. `figures/fonts/OFL.txt` contains the license with its original notice.
- The data sets are not part of this repository. The terms of their providers apply.
