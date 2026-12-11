"""Tests for ``python -m suniylash_ai.catalog import``. Only temporary SQLite files are
used, never a real database. All shops and products are made up."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from collections.abc import Iterator
from importlib.resources import files
from pathlib import Path

import pytest

from suniylash_ai.catalog import Product, cli, matching
from suniylash_ai.catalog.cli import EXIT_BAD_FILE, EXIT_ERROR, EXIT_OK, main
from suniylash_ai.config import Settings
from suniylash_ai.storage import Repository, init_db, make_engine, make_session_factory

DEMO_CSV = files("suniylash_ai.demo").joinpath("catalog.csv").read_text("utf-8")
SMALL_CSV = "sku,name,price_som,stock\nNON-1,Patir non,6000,40\nSOMSA-1,Somsa,8000,\n"


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[Settings, Repository]]:
    url = f"sqlite:///{tmp_path / 'catalog-cli.db'}"
    engine = make_engine(url)
    init_db(engine)
    repo = Repository(make_session_factory(engine))
    repo.create_tenant("other-shop", "Other Shop")
    repo.create_tenant("demo-shop", "Demo Shop")
    yield Settings(database_url=url), repo
    engine.dispose()


def run_cli(settings: Settings, *args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(args), settings=settings, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def write(tmp_path: Path, text: str, name: str = "catalog.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def tenant(repo: Repository, slug: str) -> int:
    tenant_id = repo.get_tenant_id(slug)
    assert tenant_id is not None
    return tenant_id


def test_import_the_demo_catalog(database: tuple[Settings, Repository], tmp_path: Path) -> None:
    settings, repo = database
    path = write(tmp_path, DEMO_CSV)
    code, out, err = run_cli(settings, "import", "--tenant", "demo-shop", str(path))
    assert (code, err) == (EXIT_OK, "")
    assert out == (
        "Tenant demo-shop: 22 products in catalog.csv.\n"
        "Added 22, updated 0, unchanged 0, deactivated 0.\n"
    )
    assert len(repo.list_products(tenant(repo, "demo-shop"))) == 22
    assert repo.list_products(tenant(repo, "other-shop")) == []


def test_reimport_reports_updates_and_deactivations(
    database: tuple[Settings, Repository], tmp_path: Path
) -> None:
    settings, repo = database
    run_cli(settings, "import", "--tenant", "demo-shop", str(write(tmp_path, SMALL_CSV)))
    changed = "sku,name,price_som,stock\nnon-1,Patir non,6500,40\nCHOY-1,Ko'k choy,3000,\n"
    code, out, _ = run_cli(
        settings, "import", "--tenant", "demo-shop", str(write(tmp_path, changed))
    )
    assert code == EXIT_OK
    assert "Added 1, updated 1, unchanged 0, deactivated 1." in out
    shop = tenant(repo, "demo-shop")
    assert [p.sku for p in repo.list_products(shop)] == ["non-1", "CHOY-1"]
    assert [p.sku for p in repo.list_products(shop, active_only=False)] == [
        "non-1",
        "SOMSA-1",
        "CHOY-1",
    ]


def test_dry_run_saves_nothing(database: tuple[Settings, Repository], tmp_path: Path) -> None:
    settings, repo = database
    path = write(tmp_path, SMALL_CSV)
    code, out, _ = run_cli(settings, "import", "--tenant", "demo-shop", str(path), "--dry-run")
    assert code == EXIT_OK
    assert out.splitlines() == [
        "Tenant demo-shop: 2 products in catalog.csv.",
        "Added 2, updated 0, unchanged 0, deactivated 0.",
        "Dry run: nothing was saved.",
    ]
    assert repo.list_products(tenant(repo, "demo-shop"), active_only=False) == []


def test_unknown_tenant_is_refused(database: tuple[Settings, Repository], tmp_path: Path) -> None:
    settings, repo = database
    code, out, err = run_cli(
        settings, "import", "--tenant", "no-such-shop", str(write(tmp_path, SMALL_CSV))
    )
    assert (code, out) == (EXIT_ERROR, "")
    assert err == "error: no tenant with slug 'no-such-shop'; nothing was imported\n"
    assert repo.list_products(tenant(repo, "demo-shop")) == []


def test_validation_errors_are_listed_and_nothing_is_saved(
    database: tuple[Settings, Repository], tmp_path: Path
) -> None:
    settings, repo = database
    shop = tenant(repo, "demo-shop")
    repo.replace_catalog(shop, [Product(sku="KEEP-1", name="Eski", price_tiyin=100)])
    bad = "sku,name,price_som\nA-1,Olma,abc\nA-2,,5000\nA-1,Nok,7000\n"
    code, out, err = run_cli(settings, "import", "--tenant", "demo-shop", str(write(tmp_path, bad)))
    assert (code, out) == (EXIT_BAD_FILE, "")
    assert err.startswith("error: catalog.csv: the catalog has 3 problems:\n")
    assert "- line 2, price_som: 'abc' is not a whole number of so'm" in err
    assert "- line 3, name: is empty" in err
    assert "- line 4, sku: 'A-1' is already used on line 2" in err
    assert err.endswith("Nothing was imported.\n")
    assert [p.sku for p in repo.list_products(shop)] == ["KEEP-1"]  # untouched


def test_output_holds_no_prices_and_no_other_tenant(
    database: tuple[Settings, Repository], tmp_path: Path
) -> None:
    settings, repo = database
    other = tenant(repo, "other-shop")
    repo.replace_catalog(other, [Product(sku="SECRET-1", name="Maxfiy", price_tiyin=7_777_700)])
    code, out, err = run_cli(
        settings, "import", "--tenant", "demo-shop", str(write(tmp_path, DEMO_CSV))
    )
    assert code == EXIT_OK
    printed = out + err
    for hidden in ("so'm", "89 000", "89000", "77 777", "77777", "SECRET", "Maxfiy", "sqlite"):
        assert hidden not in printed
    assert [p.sku for p in repo.list_products(other)] == ["SECRET-1"]


@pytest.mark.parametrize(
    ("content", "code", "fragment"),
    [
        (b"sku,name,price_som\nA,Caf\xe9,100\n", EXIT_BAD_FILE, "is not UTF-8 text"),
        ("\ufeffsku,name,price_som\nA,Olma,100\n".encode(), EXIT_OK, ""),
        (b"", EXIT_BAD_FILE, "the file is empty"),
    ],
)
def test_file_encodings(
    database: tuple[Settings, Repository], tmp_path: Path, content: bytes, code: int, fragment: str
) -> None:
    settings, _ = database
    path = tmp_path / "catalog.csv"
    path.write_bytes(content)
    result, _, err = run_cli(settings, "import", "--tenant", "demo-shop", str(path))
    assert result == code
    assert fragment in err


def test_missing_file(database: tuple[Settings, Repository], tmp_path: Path) -> None:
    settings, _ = database
    code, _, err = run_cli(settings, "import", "--tenant", "demo-shop", str(tmp_path / "nope.csv"))
    assert code == EXIT_ERROR
    assert err.startswith("error: cannot read ")


def test_bad_database_url_is_not_printed(tmp_path: Path) -> None:
    settings = Settings(database_url="notadb://admin:hunter2-made-up@db.example/shop")
    code, out, err = run_cli(
        settings, "import", "--tenant", "demo-shop", str(write(tmp_path, SMALL_CSV))
    )
    assert code == EXIT_ERROR
    assert "hunter2" not in out + err and "db.example" not in out + err


@pytest.mark.parametrize("argv", [[], ["import"], ["import", "file.csv"], ["export", "x"]])
def test_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv, settings=Settings(database_url="sqlite://"), stderr=io.StringIO())
    assert caught.value.code == 2


def test_module_entry_point(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'entry.db'}"
    engine = make_engine(url)
    init_db(engine)
    Repository(make_session_factory(engine)).create_tenant("demo-shop", "Demo Shop")
    engine.dispose()
    path = write(tmp_path, SMALL_CSV)
    env = {key: value for key, value in os.environ.items() if not key.startswith("DATABASE")}
    env["DATABASE_URL"] = url
    completed = subprocess.run(  # cwd: no .env file is read from the project
        [
            sys.executable,
            "-m",
            "suniylash_ai.catalog",
            "import",
            "--tenant",
            "demo-shop",
            str(path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Added 2, updated 0, unchanged 0, deactivated 0." in completed.stdout


def test_a_file_too_large_is_refused_without_reading_it_all(
    database: tuple[Settings, Repository], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, repo = database
    path = write(tmp_path, SMALL_CSV)
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", len(SMALL_CSV.encode()) - 1)
    code, out, err = run_cli(settings, "import", "--tenant", "demo-shop", str(path))
    assert (code, out) == (EXIT_BAD_FILE, "")
    assert err == f"error: catalog.csv is larger than {len(SMALL_CSV.encode()) - 1} bytes\n"
    assert repo.list_products(tenant(repo, "demo-shop")) == []
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", len(SMALL_CSV.encode()))
    assert run_cli(settings, "import", "--tenant", "demo-shop", str(path))[0] == EXIT_OK


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need a POSIX system")
def test_a_named_pipe_is_refused_without_waiting(
    database: tuple[Settings, Repository], tmp_path: Path
) -> None:
    settings, _ = database
    pipe = tmp_path / "catalog.csv"
    os.mkfifo(pipe)  # nobody writes to it: reading it would wait for ever
    code, _, err = run_cli(settings, "import", "--tenant", "demo-shop", str(pipe))
    assert (code, err) == (EXIT_BAD_FILE, "error: catalog.csv is not a regular file\n")


@pytest.mark.skipif(not Path("/dev/zero").exists(), reason="needs /dev/zero")
def test_a_device_is_refused(database: tuple[Settings, Repository]) -> None:
    settings, _ = database
    code, _, err = run_cli(settings, "import", "--tenant", "demo-shop", "/dev/zero")
    assert (code, err) == (EXIT_BAD_FILE, "error: zero is not a regular file\n")


def test_a_directory_is_refused(database: tuple[Settings, Repository], tmp_path: Path) -> None:
    settings, _ = database
    folder = tmp_path / "catalogs"
    folder.mkdir()
    code, _, err = run_cli(settings, "import", "--tenant", "demo-shop", str(folder))
    assert code in (EXIT_BAD_FILE, EXIT_ERROR)  # refused when opened, or after
    assert err.startswith(("error: catalogs is not a regular file", "error: cannot read "))


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_catalog_with_too_many_words_is_refused(
    database: tuple[Settings, Repository],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dry_run: bool,
) -> None:
    settings, repo = database
    monkeypatch.setattr(matching, "MAX_CATALOG_TERMS", 5)
    path = write(tmp_path, SMALL_CSV)
    args = ["import", "--tenant", "demo-shop", str(path)] + (["--dry-run"] if dry_run else [])
    code, out, err = run_cli(settings, *args)
    assert (code, out) == (EXIT_BAD_FILE, "")
    assert err.startswith(
        "error: catalog.csv: the catalog has too many different words for search (more "
        "than 5 words and word forms)."
    )
    assert err.endswith("\nNothing was imported.\n")
    assert repo.list_products(tenant(repo, "demo-shop")) == []
