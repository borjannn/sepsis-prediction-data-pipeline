# Sepsis: data warehouse and data mining on PhysioNet/CinC 2019

An end-to-end **ETL pipeline and data warehouse** built on the [PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) dataset: hourly ICU records of ~40,000 patients from two hospitals, labelled for **sepsis**.

The project has two parts:
- **Data warehouse:** extract the raw data, clean and transform it, and load it into a PostgreSQL warehouse with a star schema, data-quality checks and analytical (OLAP) views.
- **Data mining:** an interpretable hazard model for early sepsis warning, and five controlled experiments that show how results on this dataset can mislead. See [Data mining study](#data-mining-study).

> **Status:** all stages implemented and tested on the full dataset. See [`docs/README.md`](docs/README.md) (overview), [`docs/PROJECT.md`](docs/PROJECT.md) (how it works, and next steps for data mining), [`docs/SETUP.md`](docs/SETUP.md) (setup) and [`docs/data_profile.md`](docs/data_profile.md) (data profile).

## Quick start

```powershell
uv sync --extra dev                 # Python environment
Copy-Item .env.example .env         # then set the two passwords
docker compose up -d                # PostgreSQL 18 + TimescaleDB
python -m sepsis_pipeline doctor    # environment check
python -m sepsis_pipeline run-all   # extract -> bronze -> profile -> dbt build -> export
```

(`python -m sepsis_pipeline` and the `sepsis` command are the same CLI.)

## Data mining study

**Main finding.** In the public data, records of patients without sepsis almost never go past ICU hour 60. A rule that alarms for everyone from hour 54, without looking at the patient, earns a challenge utility of 0.281 on our test patients. Our logistic model earns 0.343, and boosted trees with 262 features 0.349.

| Read | What it is |
|---|---|
| [`paper/paper.pdf`](paper/paper.pdf) ([source](paper/paper.md)) | The paper |
| [`paper/slides.pptx`](paper/slides.pptx) | The talk, with speaker notes |
| [`notebooks/`](notebooks) | Exploration, simulation, models, pitfalls, evaluation, all executed |
| [`docs/mining/PLAN.md`](docs/mining/PLAN.md) | Plan, design decisions, tasks and status |
| [`docs/mining/LITERATURE.md`](docs/mining/LITERATURE.md) | What earlier teams decided |
| [`docs/mining/VARIABLES.md`](docs/mining/VARIABLES.md) | Variable dictionary |
| [`docs/mining/HOW_WE_WORK.md`](docs/mining/HOW_WE_WORK.md), [`DECISIONS.md`](docs/mining/DECISIONS.md) | Working rules, and what changed along the way |
| [`reports/`](reports) | Every table and figure |
| [`docs/MODELLING.md`](docs/MODELLING.md) | A second, separately written study: more models, training on the first 48 hours, and transfer between hospitals |

**Reproduce it.** Run the pipeline first (it writes `exports/`), then:

```bash
make setup      # Python 3.14 environment with the mining packages
make test       # lint and tests
make all        # features, exploration, simulation, models, Bayesian model, validation
make notebooks  # execute the notebooks
make paper      # paper and slides; needs pandoc and typst
```

`make help` lists the single stages. The test patients were scored once. To repeat that run, set `final: true` in `configs/final.yaml` and run `make test-run`. Each run writes its commit, configuration, data version and seed to `results/`.

## What the pipeline produces (full dataset)

| Layer | Contents |
|---|---|
| Bronze | 40,336 patient files (MD5-verified), 1,552,210 patient-hours, 0 quarantined |
| Silver | 10.5M validated observations; clean, imputed (capped LOCF) and feature tables; labels and challenge utility |
| Gold | Star schema: 3 facts (patient-hour, measurement, ICU stay), 5 dimensions, PK/FK constraints |
| Marts | Leakage-safe ML feature view (262 `feat_` columns), split membership, utility normalisers, 4 OLAP materialized views |
| Export | Versioned Parquet per split (train 1,083,869 / validation 233,663 / test 234,678 rows), train-only reference statistics, data dictionary, manifest |


---

## Architecture at a glance

```
PhysioNet S3 ─► Extract ─► Bronze (raw) ─► Silver (clean + features) ─► Gold (star schema) ─► Marts ─► Parquet export ─► Data Mining
                  Python       Python/Polars         dbt / SQL                 dbt / SQL           dbt        Python
                                                                                   └─► TimescaleDB add-on (time-series showcase)
```

**Stack:** Python 3.14 (Polars, httpx, psycopg, pandera, Typer, uv) · PostgreSQL 18 + TimescaleDB (Docker) · dbt-core / dbt-postgres

---

## Pipeline stages

| # | Stage | What it does |
|---|---|---|
| 0 | **Foundation** | Docker'd PostgreSQL + TimescaleDB, database schemas per layer, config, a `sepsis` CLI, and audit tables that log every run. |
| 1 | **Extract** | Downloads ~40,336 patient files (`.psv`) from PhysioNet's public S3 mirror. Downloads run in parallel, can be resumed, and each file is verified by MD5. A manifest makes reruns incremental. |
| 2 | **Bronze load, split, profiling** | Parses all files with Polars, adds lineage (patient ID, hospital, source file), validates the schema, and loads everything into `raw.*` and Parquet. Then fixes the patient-level split, **before** any data-driven decision. Finally profiles the data (missingness, distributions, assumption checks), so the cleaning rules can be checked against the data. |
| 3 | **Silver: staging and validation** | dbt models rename and type the columns, unpivot to one row per observation, and flag physiologically implausible values (ranges kept in one seed file) and harmonise units. Data-quality tests run on every build. |
| 4 | **Silver: imputation, features, labels** | Capped forward-fill (LOCF), "was measured" / "hours since measured" indicators, clinical scores (SIRS, partial qSOFA/SOFA, shock index), rolling 6 h/24 h vital-sign statistics, and sepsis onset/label engineering. Every feature uses **past data only**. |
| 5 | **Gold: star schema** | Kimball dimensional model: `fact_patient_hour`, `fact_measurement`, `fact_icu_stay`, plus dimensions for patient, hospital, ICU unit, stay-hour and clinical variable. |
| 6 | **Marts** | An ML feature table that follows a strict leakage contract (`feat_` / `meta_` / `label_` / `outcome_` columns). Includes patient-level splits (random 70/15/15, 5 CV folds, and a hospital A → B holdout) and reference statistics computed on the training set only. OLAP views (`CUBE`, `ROLLUP`, `GROUPING SETS`) for sepsis rates, vital-sign trends and pre-onset trajectories. |
| 7 | **Export and hand-off** | Versioned Parquet exports with a data dictionary and manifest, so the Data Mining team can work without running the warehouse. |
| 8 | **TimescaleDB add-on** | An isolated stage: hypertable, compression, continuous aggregates and gap-filling, plus an honest benchmark against plain PostgreSQL. |
| 9 | **Run-all and polish** | A one-command `sepsis run-all`, dbt docs/lineage, end-to-end tests (including leakage tests), and material for the course report. |

---

## Repository layout

```
├── README.md
├── docs/                 # README.md, PROJECT.md, SETUP.md, generated data profile
├── docker-compose.yml    # PostgreSQL 18 + TimescaleDB
├── src/sepsis_mining/    # Python: targets, hazard model, simulation, experiments, evaluation
├── src/sepsis_models/    # Python: the second study (docs/MODELLING.md)
├── notebooks/, reports/  # Executed notebooks; all result tables and figures
├── paper/                # Paper and slides
├── configs/              # Settings of the mining runs
├── src/sepsis_pipeline/  # Python: extract, bronze load, profiling, export, CLI
├── dbt/sepsis_dw/        # dbt: staging → silver → gold → marts, seeds, tests
├── sql/                  # DB init scripts and the TimescaleDB add-on
├── tests/                # pytest
├── data/                 # (gitignored) raw files and bronze Parquet
└── exports/              # (gitignored) versioned outputs for Data Mining
```

---

## Data source and license

Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine, 48(2), 210–217.

Dataset: PhysioNet, DOI [10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857). The project page lists **CC BY 4.0**, and the bundled `LICENSE.txt` is the **Open Database License (ODbL) v1.0**. This project gives attribution under both, and shares derived databases under the same terms.

PhysioNet: Goldberger, A., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 101(23), e215–e220.

Raw data and exports are not committed to this repository.
