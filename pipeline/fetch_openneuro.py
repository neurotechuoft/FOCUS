"""
Project FOCUS · Pipeline · download one subject from OpenNeuro

Downloads one person's files from an OpenNeuro dataset, plus the small
dataset-level files every BIDS dataset has at the top (dataset_description.json,
participants.tsv, README, task-*_eeg.json and so on, which hold settings like
the power-line frequency).

    python pipeline/fetch_openneuro.py ds006768 24 --run 04 --dry-run
    python pipeline/fetch_openneuro.py ds006768 24 --run 04

Options:
    --task NAME       only files for this task (files with no task in the name are kept)
    --run N           only this run (04 and 4 both work)
    --session NAME    only this session
    --one-recording   only the first matching recording and its own sidecar files
    --metadata-only   only the small text files (events.tsv, *.json, ...), no EEG data
    --dest data       where to put the files (default: data/, which git ignores)
    --dry-run         list every file and its size, then stop without downloading

Files keep the dataset's own layout, e.g.
    data/ds006768/sub-24/eeg/sub-24_task-MOM_run-04_eeg.edf

It uses only Python's standard library: OpenNeuro keeps every public dataset
in a public Amazon S3 bucket that plain HTTPS can read. Files that are already
there with the right size are skipped, so you can stop and rerun it. Each file
is downloaded to a ".part" name first and renamed at the end, so a cut-off
download never looks finished.

Downloaded files are data: open them with MNE, never run anything from data/.
"""

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

S3_BUCKET_URL = "https://s3.amazonaws.com/openneuro.org"
S3_XML = "{http://s3.amazonaws.com/doc/2006-03-01/}"
USER_AGENT = "FOCUS-openneuro-fetch/1.0 (python-urllib)"  # generic, no personal info
DEFAULT_DEST = Path("data")

# EEG recordings MNE can open (.fdt, .eeg and .vmrk are their companion files)
RECORDING_EXTENSIONS = (".edf", ".bdf", ".set", ".vhdr", ".fif")
# Dataset-level files worth having: small text metadata, never data
TOP_LEVEL_EXTENSIONS = (".json", ".tsv", ".txt", ".md", "")
TOP_LEVEL_MAX_BYTES = 20_000_000


@dataclass
class RemoteFile:
    key: str    # path inside the bucket, e.g. "ds006768/sub-24/eeg/sub-24_..._eeg.edf"
    size: int   # bytes

    @property
    def name(self):
        return self.key.rsplit("/", 1)[-1]


# ---------------------------------------------------------------------------
# Talking to S3
# ---------------------------------------------------------------------------
def open_url(url, timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout)


def list_objects(prefix, delimiter=None):
    """Every file under `prefix`, following S3's pages of 1000.

    Returns (files, folders). folders is only filled when delimiter="/":
    then S3 lists just one level, like `ls` instead of `ls -R`.
    """
    files, folders, token = [], [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        with open_url(f"{S3_BUCKET_URL}?{urllib.parse.urlencode(params)}") as response:
            root = ET.fromstring(response.read())
        for item in root.findall(f"{S3_XML}Contents"):
            files.append(RemoteFile(item.findtext(f"{S3_XML}Key"),
                                    int(item.findtext(f"{S3_XML}Size"))))
        folders += [p.findtext(f"{S3_XML}Prefix") for p in root.findall(f"{S3_XML}CommonPrefixes")]
        if root.findtext(f"{S3_XML}IsTruncated") != "true":
            return files, folders
        token = root.findtext(f"{S3_XML}NextContinuationToken")


# ---------------------------------------------------------------------------
# Choosing files
# ---------------------------------------------------------------------------
def clean_ids(dataset, subject):
    """Check the IDs look right (they go into the S3 address) and normalise them."""
    dataset = dataset.strip()
    if not re.fullmatch(r"ds\d{6}", dataset):
        sys.exit(f"Dataset ID should look like ds006768, not {dataset!r}")
    subject = subject.strip()
    subject = subject[4:] if subject.startswith("sub-") else subject
    if not re.fullmatch(r"[A-Za-z0-9]+", subject):
        sys.exit(f"Subject should look like 24 or sub-24, not {subject!r}")
    return dataset, subject


def strip_entity(value, name):
    value = str(value)
    return value[len(name) + 1:] if value.startswith(f"{name}-") else value


def same_label(found, wanted):
    """BIDS labels match exactly, and numbers match by value (run-4 == run-04)."""
    if found == wanted:
        return True
    return found.isdigit() and wanted.isdigit() and int(found) == int(wanted)


def entity_values(path, name):
    """All values of a BIDS entity in a path: entity_values(".../ses-1/..._run-04_eeg.edf", "run")."""
    return set(re.findall(rf"(?:^|[_/]){name}-([A-Za-z0-9]+)", path))


def matches(key, task=None, run=None, session=None):
    """Keep a file unless it names a different task, run or session.

    Files that don't mention a task/run/session at all (like electrodes.tsv
    or a top-level task json) belong to every recording, so they're kept.
    """
    for name, wanted in (("task", task), ("run", run), ("ses", session)):
        if wanted is None:
            continue
        wanted = strip_entity(wanted, name)
        found = entity_values(key, name)
        if found and not any(same_label(f, wanted) for f in found):
            return False
    return True


def recording_stem(name):
    """The part of a BIDS name every file of one recording shares:
    "sub-24_task-MOM_run-04_eeg.edf" -> "sub-24_task-MOM_run-04"."""
    return name.rsplit("_", 1)[0]


def is_recording(name):
    return name.lower().endswith(RECORDING_EXTENSIONS) and "_eeg." in name.lower()


def is_metadata(name):
    """Small text files: sidecars, events, participants. Not EEG data."""
    return Path(name).suffix.lower() in TOP_LEVEL_EXTENSIONS


def plan_download(dataset, subject, task=None, run=None, session=None, one_recording=False,
                  metadata_only=False):
    """Which files to fetch: the top-level metadata plus the subject's files."""
    dataset, subject = clean_ids(dataset, subject)
    top_files, top_folders = list_objects(f"{dataset}/", delimiter="/")
    if not top_files and not top_folders:
        sys.exit(f"Found nothing for {dataset} on OpenNeuro. Check the ID on openneuro.org.")
    top = [f for f in top_files
           if not f.name.startswith(".")
           and is_metadata(f.name)
           and f.size <= TOP_LEVEL_MAX_BYTES
           and matches(f.key, task, run, session)]

    subject_files, _ = list_objects(f"{dataset}/sub-{subject}/")
    if not subject_files:
        subjects = sorted(p.rstrip("/").split("/")[-1] for p in top_folders
                          if p.rstrip("/").split("/")[-1].startswith("sub-"))
        shown = ", ".join(subjects[:20]) + (" ..." if len(subjects) > 20 else "")
        sys.exit(f"No sub-{subject} in {dataset}. Subjects there: {shown or 'none'}")
    mine = [f for f in subject_files if matches(f.key, task, run, session)]
    if not mine:
        sys.exit(f"sub-{subject} has files, but none match task={task} run={run} "
                 f"session={session}. Try --dry-run without filters to see them.")

    if one_recording:
        recordings = sorted((f for f in mine if is_recording(f.name)), key=lambda f: f.key)
        if recordings:
            chosen = recording_stem(recordings[0].name)
            if len(recordings) > 1:
                print(f"{len(recordings)} recordings match; taking the first one, {chosen}. "
                      "Use --task / --run / --session to pick another.")
            # Keep this recording's own files, plus subject files that belong
            # to every recording (they name no task or run)
            mine = [f for f in mine
                    if f.name.startswith(chosen + "_")
                    or not (entity_values(f.name, "task") or entity_values(f.name, "run"))]
    if metadata_only:
        mine = [f for f in mine if is_metadata(f.name)]
    return top + mine


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def local_path(dest, key):
    """Where a bucket key goes on disk, refusing anything that could escape dest."""
    parts = key.split("/")
    if any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts):
        raise ValueError(f"Refusing odd file name from the server: {key!r}")
    path = Path(dest).joinpath(*parts)
    if Path(dest).resolve() not in path.resolve().parents:
        raise ValueError(f"Refusing file outside {dest}: {key!r}")
    return path


def download_file(remote, dest, attempts=3):
    path = local_path(dest, remote.key)
    if path.exists() and path.stat().st_size == remote.size:
        print(f"  have     {human_size(remote.size):>9}  {remote.key}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    url = f"{S3_BUCKET_URL}/{urllib.parse.quote(remote.key)}"

    for attempt in range(1, attempts + 1):
        try:
            done, next_note, t0 = 0, 0.1, time.perf_counter()
            with open_url(url) as response, open(partial, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    # progress for big files, every 10%
                    if remote.size > 5_000_000 and done / remote.size >= next_note:
                        speed = done / max(time.perf_counter() - t0, 1e-6)
                        print(f"           {done / remote.size:4.0%} of {remote.name} "
                              f"({human_size(speed)}/s)")
                        next_note += 0.1
            if partial.stat().st_size != remote.size:
                raise OSError(f"got {partial.stat().st_size} bytes, expected {remote.size}")
            os.replace(partial, path)  # only now does the file get its real name
            print(f"  got      {human_size(remote.size):>9}  {remote.key}")
            return path
        except (urllib.error.URLError, OSError, TimeoutError) as err:
            print(f"  attempt {attempt} of {attempts} failed for {remote.name}: {err}")
            time.sleep(2 * attempt)
    partial.unlink(missing_ok=True)
    sys.exit(f"Could not download {remote.key}. Check your connection and rerun "
             "(finished files are kept).")


def fetch(dataset, subject, task=None, run=None, session=None, dest=DEFAULT_DEST,
          dry_run=False, one_recording=False, metadata_only=False):
    """List, then download. Returns the local paths (empty on a dry run)."""
    files = plan_download(dataset, subject, task, run, session, one_recording, metadata_only)
    total = sum(f.size for f in files)
    print(f"\n{len(files)} files, {human_size(total)} ({total:,} bytes) in total:")
    for f in files:
        print(f"  {human_size(f.size):>9} {f.size:>14,}  {f.key}")
    if dry_run:
        print("\nDry run: nothing downloaded.")
        return []
    print(f"\nDownloading to {Path(dest) / clean_ids(dataset, subject)[0]}")
    return [download_file(f, dest) for f in files]


def recordings_in(paths):
    """The EEG recordings among downloaded files (what clean_eeg.py opens)."""
    return sorted(p for p in paths if is_recording(Path(p).name))


def main():
    parser = argparse.ArgumentParser(
        description="Download one subject's files from an OpenNeuro dataset.")
    parser.add_argument("dataset", help="dataset ID, e.g. ds006768")
    parser.add_argument("subject", help="subject ID, e.g. 24 or sub-24")
    parser.add_argument("--task", help="only this task")
    parser.add_argument("--run", help="only this run (04 and 4 both work)")
    parser.add_argument("--session", help="only this session")
    parser.add_argument("--one-recording", action="store_true",
                        help="only the first matching recording and its sidecar files")
    parser.add_argument("--metadata-only", action="store_true",
                        help="only small text files (events.tsv, json sidecars), no EEG data")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="download folder (default: data/, ignored by git)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list files and sizes, download nothing")
    args = parser.parse_args()
    fetch(args.dataset, args.subject, args.task, args.run, args.session, args.dest,
          args.dry_run, args.one_recording, args.metadata_only)


if __name__ == "__main__":
    main()
