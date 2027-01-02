"""Keep CST project files paired with their result directories."""

import filecmp
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path


def _taken(path):
    return path.exists() or path.is_symlink()


def _numbered(project):
    for index in count(1):
        candidate = project.with_stem(f"{project.stem}_{index}")
        if not _taken(candidate) and not _taken(candidate.with_suffix("")):
            return candidate


def _directory(path):
    """Never replace a file or follow a directory link or Windows junction."""
    return (
        not path.is_symlink()
        and path.is_dir()
        and path.resolve() == path.parent.resolve() / path.name
    )


def _ask(project, output, numbered):
    """Ask once per run, before creating folders or meshing any excitation."""
    folder = output.with_suffix("")
    print(f"Results destination already in use for {output}")
    print(f"  1. Overwrite Result and DGTD in {folder}")
    print(f"  2. Save as {numbered} with results in {numbered.with_suffix('')}")
    print("  3. Exit without making changes")
    while True:
        try:
            choice = input("Choose 1, 2 or 3: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice == "1":
            if output != project and _taken(output) and (
                not output.is_file() or not filecmp.cmp(project, output, shallow=False)
            ):
                print(f"{output} is a different project. Choose 2 or 3.")
                continue
            return True
        if choice == "2":
            return False
        if choice == "3":
            return None
        print("Enter 1, 2 or 3.")


def _copy_project(project, output):
    with project.open("rb") as src, output.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def _replace(folder, staged, names):
    # Keep the backups outside the temporary output. Even a failed rollback
    # (for example, a file locked by CST) must leave them recoverable.
    backup = Path(tempfile.mkdtemp(prefix=".previous-", dir=folder))
    with ExitStack() as rollback:
        # rmdir only succeeds after every previous directory is back in place.
        rollback.callback(backup.rmdir)
        for name in names:
            old = folder / name
            if _taken(old):
                if not _directory(old):
                    raise FileExistsError(f"Cannot replace {old} safely")
                saved = old.rename(backup / name)
                rollback.callback(saved.rename, old)
        for name in names:
            new = staged / name
            installed = new.rename(folder / name)
            rollback.callback(installed.rename, new)
        rollback.pop_all()
    shutil.rmtree(backup)


@contextmanager
def destination(project, target, *, run=False, overwrite=False):
    """Yield the final project path and the directory to write this run into."""
    project = Path(project)
    output = project if target is None else Path(target)
    if output.suffix.lower() != ".cst" or output.stem in (".", ".."):
        raise ValueError("Specify a .cst project path")
    if not isinstance(overwrite, bool) and not (run and overwrite is None):
        raise TypeError("overwrite must be True or False")
    if overwrite and target is not None:
        raise ValueError("Use overwrite=True on the input project without a separate target")
    folder = output.with_suffix("")
    names = ("DGTD", "Result") if run else ("Result",)
    if target is not None:
        busy = _taken(output) or _taken(folder)
    else:
        busy = (_taken(folder) and not _directory(folder)) or any(
            _taken(folder / name) for name in names
        )
    if busy and not overwrite:
        numbered = _numbered(output)
        if overwrite is None:
            overwrite = _ask(project, output, numbered)
            if overwrite is None:
                yield None, None
                return
        if not overwrite:
            output = numbered
            folder = output.with_suffix("")
            print(f"Saving results in {folder} for {output}")
    if overwrite:
        for path in (folder, *(folder / name for name in names)):
            if _taken(path) and not _directory(path):
                raise FileExistsError(f"Cannot replace {path} safely")
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".gprMax-", dir=folder) as tmp:
            staged = Path(tmp)
            yield output, staged
            if output != project and not _taken(output):
                _copy_project(project, output)
            _replace(folder, staged, names)
        return

    if output != project:
        # Reserve the directory before starting a potentially long solve.
        folder.mkdir(parents=True)
    yield output, folder
    if output != project:
        _copy_project(project, output)
