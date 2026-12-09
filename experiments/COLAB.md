# Running the experiment notebooks on Google Colab

Optional. The executed notebooks in [`notebooks/`](notebooks/) are the record of
the Phase 1 results; Colab is only for rerunning them. Every notebook runs on
Colab as it is: open it in Colab with File > Open notebook > GitHub, from this
repository. The code comes from this (public) repository; the
data does not: it is about 1.7 GB and is kept out of git. It is uploaded once
to Google Drive as three zips (about 490 MB together).

**Nothing is trained again.** The zips contain the saved predictions of every
trained model, so a Colab **CPU** runtime is enough for every notebook except
an intentional retraining run (notebook 03, or `RUN = "retrain"`).

## What each notebook can do on Colab

Notebooks 05, 06 and 07 have a switch in their first cell:

| `RUN =` | What happens | Runtime |
| --- | --- | --- |
| `"saved"` (default) | Shows the stored results (gate decision, replay tables) | CPU, about a minute |
| `"recompute"` | Recomputes every number from the saved data and the saved model predictions: fitted BKT, the cross-fitted logistic baseline, the bootstrap intervals, the promotion decision, the replay, the absence analysis. Shows the recomputed gate next to the saved one | CPU, a few minutes |
| `"retrain"` | Trains the deep model again | GPU, hours |

Notebooks 01, 02, 04 and A1 always compute their tables and figures from the
data and the saved predictions; they have no switch. Notebook 03 trains only
with `DRY_RUN = False`.

## One-time setup (the repository owner)

1. **Build the zips** on the machine that holds `data/` and `courses/`:

   ```bash
   .venv-kt/bin/python experiments/make_colab_bundle.py
   # data/colab/kt_benchmark.zip      notebooks 01-05, A1
   # data/colab/real_learners.zip     notebook 06
   # data/colab/reference_course.zip  notebook 07
   ```

   Each zip holds a `BUNDLE_MANIFEST.json` with the SHA-256 of every file and
   the git commit it was built from. Model checkpoints are left out.

2. **Upload** the three zips to Google Drive into a folder `DACN261` at the top
   of *My Drive*: `MyDrive/DACN261/kt_benchmark.zip`, and so on.

3. **Push the code** the notebooks need. Colab clones the `main` branch of the
   public repository, so the notebooks and `experiments/colab.py` must be
   merged there.

## Running a notebook (anyone with the Drive folder)

1. Open the notebook's badge (or *File → Open notebook → GitHub* and paste the
   notebook's URL).
2. *Runtime → Change runtime type*: CPU is enough.
3. *Runtime → Run all*. Allow Google Drive access when asked. The first cell
   clones the repository, unpacks the zip once per session and prints where the
   notebook ran: Colab, Python and library versions, GPU, the code's git commit
   and the data zip's checksum.
4. To keep the run as the published record: *File → Download → Download .ipynb*,
   replace the file in `experiments/notebooks/` and commit it. Its outputs then
   show the Colab environment.

## Notes

- A reviewer without access to the Drive folder can still read every saved
  output on GitHub. To rerun, they need the public datasets (EdNet: download
  links in [`ednet_kt3/README.md`](ednet_kt3/README.md)) and the commands in
  [README.md](README.md).
- Notebooks 01–04 and A1 copy figures and tables into the report folder only
  on a local run; on Colab they stay in `data/benchmarks/report/` of the
  session.
- After a retraining run on Colab, `colab.save_to_drive("data/benchmarks")`
  zips the new runs to `MyDrive/DACN261/outputs/`; unzip that into the
  repository root locally.
- Recomputing reproduces the saved numbers exactly: the bootstrap uses a fixed
  seed and the baselines are deterministic. Training again would not (GPU
  nondeterminism; the temperature on EdNet-KT3, for example, is 1.46 in the
  saved run and 1.66 in a repeated one).
