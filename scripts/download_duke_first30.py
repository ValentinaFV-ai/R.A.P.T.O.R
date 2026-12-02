#!/usr/bin/env python3
"""Download the precontrast and first-post DCE series for Duke cases 1-30."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


API_ROOT = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "Duke-Breast-Cancer-MRI"


def api_json(endpoint: str, **params: str) -> list[dict]:
    url = f"{API_ROOT}/{endpoint}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "RAPTOR-Duke-preparer/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def text(series: dict, key: str) -> str:
    return str(series.get(key, "") or "").strip()


def choose_series(series: list[dict], patient: str) -> tuple[dict, dict]:
    mr = [item for item in series if text(item, "Modality").upper() == "MR"]

    def descriptions(item: dict) -> str:
        return " ".join(
            [text(item, "SeriesDescription"), text(item, "ProtocolName")]
        ).lower()

    explicit_pre = [item for item in mr if "dyn pre" in descriptions(item)]
    pre = explicit_pre or [
        item
        for item in mr
        if any(token in descriptions(item) for token in ("dyn", "dynamic", "multiphase"))
        and not re.search(r"\bph\s*[1-9]\b", descriptions(item))
        and "pass" not in descriptions(item)
    ]
    explicit_post = [
        item
        for item in mr
        if "dyn 1st pass" in descriptions(item)
        or "dyn first pass" in descriptions(item)
        or "1st post" in descriptions(item)
        or "first post" in descriptions(item)
    ]
    post = explicit_post or [
        item for item in mr if re.search(r"\bph\s*1\b", descriptions(item))
    ]
    if len(pre) != 1 or len(post) != 1:
        available = "; ".join(
            f"#{text(item, 'SeriesNumber')} {text(item, 'SeriesDescription')}"
            for item in mr
        )
        raise RuntimeError(
            f"{patient}: expected exactly one dyn pre and one dyn 1st pass series; "
            f"found {len(pre)} and {len(post)}. Available: {available}"
        )
    if text(pre[0], "SeriesInstanceUID") == text(post[0], "SeriesInstanceUID"):
        raise RuntimeError(f"{patient}: selected the same UID for both DCE phases")
    return pre[0], post[0]


def download_with_resume(url: str, destination: Path, attempts: int = 5) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "RAPTOR-Duke-preparer/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                append = offset > 0 and response.status == 206
                mode = "ab" if append else "wb"
                with partial.open(mode) as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if not zipfile.is_zipfile(partial):
                raise RuntimeError("downloaded response is not a valid ZIP archive")
            partial.replace(destination)
            return
        except (OSError, RuntimeError, urllib.error.URLError) as error:
            if attempt == attempts:
                raise RuntimeError(f"download failed after {attempts} attempts: {error}") from error
            time.sleep(min(30, 2**attempt))


def safe_extract(archive: Path, destination: Path) -> None:
    marker = destination / ".complete"
    if marker.is_file():
        return
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        members = [item for item in bundle.infolist() if not item.is_dir()]
        if not members:
            raise RuntimeError(f"empty archive: {archive}")
        for item in members:
            target = (destination / item.filename).resolve()
            if root not in target.parents:
                raise RuntimeError(f"unsafe archive member: {item.filename}")
        bundle.extractall(destination)
    marker.write_text(f"{len(members)} files\n", encoding="utf-8")


def size_bytes(series: dict) -> int:
    for key in ("TotalSizeInBytes", "SeriesSizeInBytes"):
        try:
            return int(series.get(key, 0) or 0)
        except (TypeError, ValueError):
            pass
    return 0


def build_plan() -> list[dict]:
    plan = []
    for number in range(1, 31):
        patient = f"Breast_MRI_{number:03d}"
        series = api_json(
            "getSeries", Collection=COLLECTION, PatientID=patient, Modality="MR"
        )
        pre, post = choose_series(series, patient)
        for phase, selected in (("precontrast", pre), ("postcontrast_1", post)):
            plan.append(
                {
                    "patient_id": patient,
                    "phase": phase,
                    "series_uid": text(selected, "SeriesInstanceUID"),
                    "series_number": text(selected, "SeriesNumber"),
                    "series_description": text(selected, "SeriesDescription"),
                    "image_count": text(selected, "ImageCount"),
                    "size_bytes": size_bytes(selected),
                }
            )
        print(f"Planned {patient}", flush=True)
    return plan


def write_manifest(rows: list[dict], destination: Path) -> None:
    fields = list(rows[0]) + ["dicom_path", "archive_path", "status"]
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.destination.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "duke_first30_download_plan.json"
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan = build_plan()
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    total = sum(int(row["size_bytes"]) for row in plan)
    print(f"Selected {len(plan)} series; reported total {total / 2**30:.2f} GiB", flush=True)
    if args.plan_only:
        return

    completed = []
    for index, row in enumerate(plan, 1):
        patient_root = root / row["patient_id"]
        archive = patient_root / f"{row['phase']}.zip"
        dicom = patient_root / row["phase"]
        patient_root.mkdir(parents=True, exist_ok=True)
        try:
            if not archive.is_file() or not zipfile.is_zipfile(archive):
                url = f"{API_ROOT}/getImage?{urllib.parse.urlencode({'SeriesInstanceUID': row['series_uid']})}"
                print(f"[{index}/60] Downloading {row['patient_id']} {row['phase']}", flush=True)
                download_with_resume(url, archive)
            else:
                print(f"[{index}/60] Reusing {archive.name} for {row['patient_id']}", flush=True)
            safe_extract(archive, dicom)
            status = "complete"
        except Exception as error:
            status = f"ERROR: {error}"
            print(status, flush=True)
        completed.append(
            {
                **row,
                "dicom_path": str(dicom),
                "archive_path": str(archive),
                "status": status,
            }
        )
        write_manifest(completed, root / "duke_first30_image_manifest.csv")
    failures = [row for row in completed if row["status"] != "complete"]
    print(f"Finished: {len(completed) - len(failures)}/60 series complete", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
