"""Command-line rendering of structure files."""

from pathlib import Path
from typing import Annotated

import typer
from ase.io import ParseError, read
from ase.io.formats import UnknownFileTypeError

from . import RenderConfig, render

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Render atomic structures."""


@app.command("render")
def render_structure(
    structure: Annotated[Path, typer.Argument(dir_okay=False)],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", dir_okay=False)
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", dir_okay=False)
    ] = None,
) -> None:
    """Render a structure. By default, save a PNG next to the input file."""
    try:
        settings = RenderConfig.load(config) if config is not None else None
    except (OSError, ValueError) as exc:
        typer.echo(f"Could not load configuration: {exc}", err=True)
        raise typer.Exit(1) from exc

    try:
        atoms = read(structure, index=-1)
    except (
        IndexError,
        OSError,
        ParseError,
        RuntimeError,
        StopIteration,
        UnknownFileTypeError,
        ValueError,
    ) as exc:
        if isinstance(exc, StopIteration):
            detail = "no valid frames found"
        elif isinstance(exc, UnknownFileTypeError):
            detail = f"unrecognized file format ({exc})"
        else:
            detail = str(exc)
        typer.echo(f"Could not read structure {structure}: {detail}", err=True)
        raise typer.Exit(1) from exc

    output = output or structure.with_suffix(".png")
    try:
        destination = render(atoms, config=settings, output=output)
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"Could not render {structure} to {output}: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(destination)
