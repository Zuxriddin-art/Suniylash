"""Command line for catalogs: import a tenant's catalog from a CSV file.

    python -m suniylash_ai.catalog import --tenant <slug> <file.csv> [--dry-run]

It reads ``DATABASE_URL`` (see ``.env.example``), creates missing tables, checks that the
tenant exists and that the whole file is valid (see
:mod:`suniylash_ai.catalog.csv_import`), then replaces the tenant's catalog with
``Repository.replace_catalog``: new SKUs are added, changed ones updated, and SKUs
missing from the file deactivated (never deleted). With ``--dry-run`` it only reports
what would change. Nothing is written when the file has any problem, or when the
catalog has too many different words for search (``catalog.check_catalog_size``).

Only a regular file is read (not a pipe or a device), and at most ``MAX_FILE_BYTES`` of
it. Output is counts only: no prices, nothing of other tenants and never the database
URL. Exit codes: 0 done, 1 the file has problems, 2 usage, configuration, tenant or
database problems.
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from suniylash_ai.catalog.csv_import import MAX_CSV_CHARACTERS, CatalogError, parse_catalog_csv
from suniylash_ai.catalog.matching import CatalogTooLarge
from suniylash_ai.config import ConfigError, Settings, load_settings
from suniylash_ai.storage import (
    ImportReport,
    Repository,
    init_db,
    make_engine,
    make_session_factory,
)

EXIT_OK = 0
EXIT_BAD_FILE = 1
EXIT_ERROR = 2
# UTF-8 needs at most 4 bytes per character.
MAX_FILE_BYTES = 4 * MAX_CSV_CHARACTERS


class _Problem(Exception):
    """A problem to report on stderr with an exit code."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m suniylash_ai.catalog",
        description="Manage tenant product catalogs.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser(
        "import",
        help="replace a tenant's catalog with a CSV file",
        description=(
            "Replace a tenant's catalog with a CSV file (columns: sku, name, aliases, "
            "category, price_som, stock, unit). SKUs missing from the file are deactivated, "
            "never deleted."
        ),
    )
    importer.add_argument("--tenant", required=True, help="the tenant's slug")
    importer.add_argument("file", type=Path, help="the catalog CSV file, UTF-8")
    importer.add_argument(
        "--dry-run",
        action="store_true",
        help="check the file and show what would change, without saving anything",
    )
    return parser


def _read(path: Path) -> str:
    # O_NONBLOCK: opening a named pipe that nobody writes to must not hang; it is refused
    # below like any other file that is not a regular file (/dev/zero would never end).
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        with open(os.open(path, flags), "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise _Problem(f"{path.name} is not a regular file", EXIT_BAD_FILE)
            # One byte more than allowed tells a file that is too big (even one that grew
            # after it was opened) without ever reading more.
            data = file.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise _Problem(f"cannot read {path}: {reason}", EXIT_ERROR) from None
    if len(data) > MAX_FILE_BYTES:
        raise _Problem(f"{path.name} is larger than {MAX_FILE_BYTES} bytes", EXIT_BAD_FILE)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise _Problem(
            f"{path.name} is not UTF-8 text; in Excel save it as 'CSV UTF-8'", EXIT_BAD_FILE
        ) from None


def _report(slug: str, count: int, path: Path, report: ImportReport, dry_run: bool) -> str:
    lines = [
        f"Tenant {slug}: {count} products in {path.name}.",
        f"Added {report.added}, updated {report.updated}, unchanged {report.unchanged}, "
        f"deactivated {report.deactivated}.",
    ]
    if dry_run:
        lines.append("Dry run: nothing was saved.")
    return "\n".join(lines)


def _import(args: argparse.Namespace, settings: Settings | None, out: TextIO) -> None:
    if settings is None:
        try:
            settings = load_settings()
        except ConfigError as exc:
            raise _Problem(str(exc), EXIT_ERROR) from None
    try:
        engine = make_engine(settings.database_url)
    except (SQLAlchemyError, ValueError) as exc:
        # The URL may hold a password, so only the kind of error is shown.
        raise _Problem(f"DATABASE_URL is not usable ({type(exc).__name__})", EXIT_ERROR) from None
    try:
        # init_db creates missing tables, on a dry run too (tables only, never rows). There
        # are no migrations yet: B23's first migration must include the products, catalogs
        # and order_previews tables added with catalog import and order confirmation.
        init_db(engine)
        repo = Repository(make_session_factory(engine))
        tenant_id = repo.get_tenant_id(args.tenant)
        if tenant_id is None:
            raise _Problem(f"no tenant with slug {args.tenant!r}; nothing was imported", EXIT_ERROR)
        try:
            products = parse_catalog_csv(_read(args.file))
        except CatalogError as exc:
            raise _Problem(
                f"{args.file.name}: {exc}\nNothing was imported.", EXIT_BAD_FILE
            ) from None
        try:
            report = repo.replace_catalog(tenant_id, products, dry_run=args.dry_run)
        except CatalogTooLarge as exc:
            raise _Problem(
                f"{args.file.name}: {exc}\nNothing was imported.", EXIT_BAD_FILE
            ) from None
    except SQLAlchemyError as exc:
        raise _Problem(
            f"database error ({type(exc).__name__}); nothing was imported", EXIT_ERROR
        ) from None
    finally:
        engine.dispose()
    print(_report(args.tenant, len(products), args.file, report, args.dry_run), file=out)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the command line and return its exit code. ``settings`` defaults to
    :func:`load_settings` (environment and ``.env``); tests pass their own."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    args = build_parser().parse_args(argv)
    try:
        _import(args, settings, out)
    except _Problem as problem:
        print(f"error: {problem}", file=err)
        return problem.code
    return EXIT_OK


__all__ = ["EXIT_BAD_FILE", "EXIT_ERROR", "EXIT_OK", "build_parser", "main"]
