"""Command line for the mining study: `python -m sepsis_mining <stage>`.

Heavy imports happen inside the commands, so `--help` stays fast.
"""

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="Interpretable early-warning models for sepsis.", no_args_is_help=True)
console = Console()


@app.command()
def features() -> None:
    """Build the versioned analysis table and the feature dictionary."""
    from sepsis_mining.config import TABLES
    from sepsis_mining.data import load_table
    from sepsis_mining.features import dictionary

    table, version = load_table()
    TABLES.mkdir(parents=True, exist_ok=True)
    dictionary().write_csv(TABLES / "feature_dictionary.csv")
    console.print(f"[green]{version}[/green]: {table.height:,} patient-hours")


@app.command()
def eda() -> None:
    """Explore the training patients; write the variable dictionary."""
    from sepsis_mining.studies import eda as study
    from sepsis_mining.studies import variables

    study.run()
    variables.write()


@app.command()
def simulate(config: str = "simulation") -> None:
    """Rehearse on synthetic data; fails if the acceptance gate is not met."""
    from sepsis_mining.studies.simulation import run

    checks = run(config)
    for name, ok in checks.items():
        console.print(f"  {'[green]pass[/green]' if ok else '[red]FAIL[/red]'}  {name}")
    if not all(checks.values()):
        raise typer.Exit(code=1)


@app.command()
def fit(
    names: list[str] = typer.Argument(None, help="Model names; all of them when omitted."),
) -> None:
    """Fit the models on training patients, including those for the hospital experiment."""
    from sepsis_mining.studies import pitfalls, zoo

    zoo.run(names or None)
    if not names:
        pitfalls.fit_missingness()


@app.command()
def report() -> None:
    """Coefficient tables, sensitivity checks and model figures."""
    from sepsis_mining.studies.model_report import run

    run()


@app.command()
def bayes() -> None:
    """Bayesian hazard model on a small sample."""
    from sepsis_mining.studies.bayes import run

    run()


@app.command()
def splits() -> None:
    """Row split against patient split, and the published recipe. Never uses test patients."""
    from sepsis_mining.runs import start_run
    from sepsis_mining.studies import pitfalls

    for study in (pitfalls.row_split, pitfalls.recipe):
        with start_run(study.__name__, {}, seed=pitfalls.SEED) as r:
            study(r)


@app.command()
def validate() -> None:
    """Choose thresholds on validation patients, compare all models, run the experiments."""
    from sepsis_mining.studies.final import validation_run

    validation_run()


@app.command()
def test() -> None:
    """Score the test patients. Refuses unless configs/final.yaml says `final: true`."""
    from sepsis_mining.studies.final import final_run

    final_run()


@app.command()
def runs(last: int = typer.Option(20, help="How many runs to show.")) -> None:
    """List recorded runs."""
    from sepsis_mining.runs import collect_runs

    table = Table("run", "status", "commit", "config", "seed", "seconds")
    for r in collect_runs()[-last:]:
        commit = (r["git_commit"] or "")[:7] + ("*" if r["git_dirty"] else "")
        table.add_row(
            r["run_id"], r["status"], commit, r["config_hash"], str(r["seed"]), str(r["seconds"])
        )
    console.print(table)
    console.print("* the working tree had uncommitted changes in src, configs or third_party")


if __name__ == "__main__":
    app()
