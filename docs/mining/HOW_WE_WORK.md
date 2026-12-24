# How we work

One page for Borjan, Andrej and Martin. The [plan](PLAN.md) says *what* we do, this page says *how*.

## Set up

1. Get the data ready once, with the pipeline: [../SETUP.md](../SETUP.md). The mining code only needs the folder `exports/v1_<date>/`. You can copy it from a teammate instead of building it.
2. Install: `make setup` (needs [uv](https://docs.astral.sh/uv/); it installs Python 3.14 itself).
3. Check: `make test`.

## Reproduce everything

```bash
make features     # analysis table
make eda          # exploration, variable dictionary
make simulate     # rehearsal on synthetic data; stops here if the acceptance gate fails
make fit          # all models
make report       # coefficients, sensitivity checks
make bayes        # Bayesian model
make splits       # row split against patient split
make validate     # thresholds, comparison and experiments on validation patients
make test-run     # test patients; locked, see below
make notebooks    # execute the notebooks
make paper        # PDF, DOCX and slides
```

`make all` runs everything except the test run. `make help` lists the stages.

## Where things live

| What | Where | In git? |
|---|---|---|
| Code | `src/sepsis_mining/` | Yes |
| Settings of a run | `configs/*.yaml` | Yes |
| Tables and figures used in the paper | `reports/` | Yes |
| Run records, models, predictions | `results/` | No |
| Analysis table | `data/mining/<version>/` | No |

Patient data never goes into git. To share prediction files, attach them to a GitHub release.

## Run records

Every run writes `results/<run_id>/run.json`: commit, settings, data version, seed, package versions, metrics. `python -m sepsis_mining runs` lists them. A star next to the commit means there were uncommitted changes, so do not quote that run in the paper.

## Branches

1. One branch per task, named after what it does: `feature/alarm-timing`.
2. Commit small steps. Run `make test` before pushing.
3. The reviewer named in the plan reads the code, reruns it and tries to find a mistake.
4. Merge to `main` with `git merge --no-ff`, then tick the tracker in the plan. Only the owner ticks "Owner reviewed".

## Add an experiment

1. Write down the question and the expected answer in [§5 of the plan](PLAN.md#5-questions-and-expectations-written-down-before-the-results) **before** running it.
2. Add a function to `src/sepsis_mining/studies/`. Load data with `load_table()`, wrap the work in `start_run(...)`, and write tables with `save_table`.
3. Change one thing at a time and score both versions on the same rows.
4. Use validation patients.

## Test patients

The test split is locked. Scoring it needs `final: true` in `configs/final.yaml`, and that happens once ([§9 of the plan](PLAN.md#9-rules-for-using-the-test-set)). If a bug is found later, fix it, rerun everything, and keep the old numbers in [DECISIONS.md](DECISIONS.md).
