import shutil
from pathlib import Path

from git import Repo

REPO_DIR = "repos"


def clone_repo(repo_url: str) -> str:
    """Clone a repository from the given URL and return the local path."""
    repo_dir = Path(REPO_DIR)
    repo_dir.mkdir(parents=True, exist_ok=True)

    repo_name = repo_url.split("/")[-1].replace(".git", "")
    path = repo_dir / repo_name

    # Repository clones are disposable index inputs. Always fetch a fresh
    # snapshot so re-indexing the same URL cannot silently reuse stale code.
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    Repo.clone_from(repo_url, path)
    return str(path)
