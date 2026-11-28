"""Checks that nothing private ends up in the shared repo.

Team rules: raw EEG never goes on GitHub (it's big, and anything recorded from
people has to stay private), and since the whole team shares this repo, no
file may contain someone's computer paths or personal email address.

These tests ask git which files are in the repo (`git ls-files`), so they
check exactly what would be pushed. Files you created but haven't committed
are checked too, unless .gitignore already covers them, so you find out
before you commit. If git isn't installed or this isn't a git checkout (a ZIP
download), they are skipped.

Fixing a failure: for a file that shouldn't be in the repo at all, run
`git rm --cached <file>` (this keeps your copy on disk) and commit. For a
personal path or email inside a file, edit it out, e.g. use a path relative
to the repo folder.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import pytest

REPO = Path(__file__).resolve().parents[1]

EEG_EXTENSIONS = (".edf", ".bdf", ".set", ".fdt", ".vhdr", ".vmrk", ".eeg", ".fif")
PRIVATE_FOLDERS = {"outputs", "week1_outputs", ".venv", "data", "sessions", "profiles"}

# Any absolute Windows path (a drive letter, then \ or /): shared code must use paths
# relative to the repo, because nobody else has your drive layout. A
# placeholder like X:\<folder> is fine.
WINDOWS_HOME = re.compile(r"\b[A-Za-z]:(?:\\{1,2}|/)(?!<)[\w$.-]+", re.IGNORECASE)
# A Mac/Linux home folder, a Mac volume, or a Windows drive seen from WSL.
UNIX_HOME = re.compile(r"(?<![\w.~-])/(?:(?:Users|home|Volumes)/(?!runner/)[A-Za-z0-9._-]+/"
                       r"|mnt/[A-Za-z]/)")
# An email address. Only real email endings, so code like `X@W.shape` isn't one.
EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
    r"\.(?:com|ca|org|net|edu|io|gov|ai|co|me|dev|app|info|xyz|email|mail|live|online"
    r"|uk|us|de|fr|nl|be|ch|at|it|es|pt|se|no|fi|dk|pl|cz|ie|eu|ru|ua|tr|il|ae|sa"
    r"|cn|hk|tw|jp|kr|sg|my|th|vn|ph|id|in|pk|au|nz|br|mx|ar|cl|za|ng|ke|eg)\b",
    re.IGNORECASE)
ALLOWED_EMAILS = {"leadership@neurotechuoft.ca", "git@github.com"}

# Binary files can't hold readable paths or emails worth checking
BINARY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".pdf", ".zip",
                     ".gz", ".npy", ".npz", ".pkl", ".joblib", ".pyc", ".xlsx", ".docx",
                     ".pptx", ".mp4", ".mp3", ".wav", ".ttf", ".woff", ".woff2"}
MAX_TEXT_BYTES = 5_000_000


@pytest.fixture(scope="module")
def repo_files():
    """Paths (like 'signal_processing/clean_eeg.py') of every file in the repo."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    try:
        top = subprocess.run([git, "rev-parse", "--show-toplevel"], cwd=REPO,
                             capture_output=True, text=True, check=True, timeout=60)
        if not os.path.samefile(top.stdout.strip(), REPO):
            pytest.skip("this folder isn't the top of its own git repo")
        listed = subprocess.run([git, "ls-files", "-z", "--cached", "--others",
                                 "--exclude-standard"], cwd=REPO,
                                capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("not a git checkout")
    files = sorted({f for f in listed.stdout.decode("utf-8").split("\0") if f})
    assert files, "git lists no files at all"
    return files


def is_allowed_email(address):
    local, _, domain = address.lower().partition("@")
    return (address.lower() in ALLOWED_EMAILS
            or local.startswith(("noreply", "no-reply")) or "noreply" in domain
            or domain in ("example.com", "example.org", "example.net"))


def read_text(path):
    """The file's text, or None for binary, very big or missing files."""
    if path.suffix.lower() in BINARY_EXTENSIONS or not path.is_file():
        return None
    if path.stat().st_size > MAX_TEXT_BYTES:
        return None
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def test_no_eeg_data_files(repo_files):
    found = [f for f in repo_files if f.lower().endswith(EEG_EXTENSIONS)]
    assert not found, f"EEG data must not be in the repo: {found}"


def test_nothing_in_private_folders(repo_files):
    found = [f for f in repo_files
             if PRIVATE_FOLDERS & set(PurePosixPath(f).parts[:-1])]
    assert not found, (f"These folders stay on your computer ({', '.join(sorted(PRIVATE_FOLDERS))}), "
                       f"but these files from them are in the repo: {found}")


def test_no_saved_models(repo_files):
    # .joblib files are fitted per-person models and baselines: personal data
    found = [f for f in repo_files if f.lower().endswith(".joblib")]
    assert not found, f"Saved models must not be in the repo: {found}"


def test_no_personal_paths_or_emails(repo_files):
    problems = []
    for name in repo_files:
        text = read_text(REPO / name)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for pattern in (WINDOWS_HOME, UNIX_HOME):
                for match in pattern.finditer(line):
                    problems.append(f"{name}:{number}: personal path {match.group()}")
            for match in EMAIL.finditer(line):
                if not is_allowed_email(match.group()):
                    problems.append(f"{name}:{number}: email address {match.group()}")
    assert not problems, "Private details in shared files:\n" + "\n".join(problems)


# ---------------------------------------------------------------------------
# The checks above only work if their patterns do. (The examples are glued
# together from pieces so this file doesn't contain them itself.)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "C:" + "\\" + "Users" + "\\" + "alex" + "\\FOCUS",
    "C:" + "\\\\" + "Users" + "\\\\" + "alex",       # as written inside a Python string
    "d:" + "/" + "users" + "/" + "alex/FOCUS",
    "cd /" + "Users/alex/FOCUS",
    "cd /" + "home/alex/FOCUS",
    "D:" + "\\" + "Projects" + "\\" + "FOCUS" + "\\data",     # any drive, not just Users
    "D:" + "/" + "Data/alex/ds006768",
    "ls /" + "mnt/c/" + "Users/alex",
    "open /" + "Volumes/alex/EEG",
])
def test_path_patterns_catch_personal_paths(text):
    assert WINDOWS_HOME.search(text) or UNIX_HOME.search(text)


@pytest.mark.parametrize("text", [
    "X:/<folder>/FOCUS",                     # a placeholder, not a real path
    "https://openneuro.org/datasets/ds006768",
    r".venv\Scripts\activate",
    "https://example.com/home/page/",
    "/home/runner/work/FOCUS",               # GitHub's own CI machine
    "signal_processing/clean_eeg.py",
])
def test_path_patterns_ignore_normal_text(text):
    assert not WINDOWS_HOME.search(text) and not UNIX_HOME.search(text)


@pytest.mark.parametrize("address, allowed", [
    ("alex.smith" + "@" + "mail.utoronto.ca", False),
    ("someone" + "@" + "gmail.com", False),
    ("someone" + "@" + "studio.nl", False),
    ("someone" + "@" + "web.xyz", False),
    ("leadership@neurotechuoft.ca", True),
    ("noreply@anthropic.com", True),
    ("12345+alex" + "@" + "users.noreply.github.com", True),
])
def test_email_pattern(address, allowed):
    assert EMAIL.fullmatch(address)
    assert is_allowed_email(address) == allowed


@pytest.mark.parametrize("text", ["y = X@W.shape", "uses: actions/checkout@v7", "@pytest.fixture"])
def test_email_pattern_ignores_code(text):
    assert not EMAIL.search(text)


def test_gitignore_still_blocks_private_files(repo_files):
    # .gitignore is the first line of defence; make sure nobody removed these rules
    samples = ["recording.edf", "sub-01/eeg/run1.bdf", "study.set", "study.fdt",
               "rec.vhdr", "rec.vmrk", "rec.eeg", "rec_raw.fif", "outputs/table.csv",
               "week1_outputs/plot.png", ".venv/lib/x.py", "data/ds008496/x.json",
               "sessions/2026-11-29/log.csv", "profiles/alex/model.joblib", "model.joblib"]
    result = subprocess.run([shutil.which("git"), "check-ignore", "--no-index", *samples],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    ignored = set(result.stdout.split())
    not_ignored = [s for s in samples if s not in ignored]
    assert not not_ignored, f".gitignore no longer ignores: {not_ignored}"
