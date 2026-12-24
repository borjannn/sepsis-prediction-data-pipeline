"""Command line for the mining study: `python -m sepsis_mining <stage>`."""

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
def simulate(config: str = "simulation") -> None:
    """Rehearse on synthetic data; fails if the acceptance gate is not met."""
    from sepsis_mining.studies.simulation import run

    checks = run(config)
    for name, ok in checks.items():
        console.print(f"  {'[green]pass[/green]' if ok else '[red]FAIL[/red]'}  {name}")
    if not all(checks.values()):
        raise typer.Exit(code=1)


@app.command()
def runs(last: int = typer.Option(20, help="How many runs to show.")) -> None:
    """List recorded runs."""
    from sepsis_mining.runs import collect_runs

    table = Table("run", "status", "commit", "config", "seed", "seconds")
    for r in collect_runs()[-last:]:
        commit = (r["git_commit"] or "")[:7] + ("*" if r["git_dirty"] else "")
        table.add_row(r["run_id"], r["status"], commit, r["config_hash"], str(r["seed"]),
                      str(r["seconds"]))  # fmt: skip
    console.print(table)
    console.print("* the working tree had uncommitted changes in src, configs or third_party")


if __name__ == "__main__":
    app()
