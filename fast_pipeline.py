"""Fast in-memory radiology/pathology matching for the Streamlit application."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import ast
import hashlib
import json
import os
import re
import shutil

import nibabel as nib
import numpy as np
import pandas as pd

from fusion_algorithm import label_native
from pipeline import mri_root


PIPELINE_VERSION = "fast-matching-v2"
REPORT_COLS = ["VisitCycle", "FormCycle", "RepeatNumber", "les_all", "les_zone",
               "les_t2", "les_d", "les_adc"]
SCORES = {(3, 3): 6, (3, 4): 7, (4, 3): 7, (3, 5): 8, (4, 4): 8,
          (5, 3): 8, (4, 5): 9, (5, 4): 9, (5, 5): 10}


def _patient_source_dir(root, pid):
    return mri_root(root) / str(pid)


def patient_mri_file(root, pid, value):
    """Resolve one MRI file and selectively stage it in the Colab cache."""
    name = Path(str(value).replace("\\", "/")).name
    source = _patient_source_dir(root, pid) / name
    cache_root = os.environ.get("RAPTOR_LOCAL_MRI_CACHE")
    if not cache_root:
        return source
    destination = Path(cache_root).expanduser().resolve() / str(pid) / name
    # A small PROMIS-mask supplement may already have been extracted into the
    # local cache when the lightweight imaging package omitted reference masks.
    if destination.is_file():
        return destination
    if not source.is_file():
        return source
    if not destination.is_file() or destination.stat().st_size != source.stat().st_size:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    return destination


def _path_items(value):
    text = str(value or "").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            values = json.loads(text)
        except json.JSONDecodeError:
            values = ast.literal_eval(text)
    else:
        values = [text]
    if not isinstance(values, list):
        raise ValueError(f"Invalid image path list: {value}")
    return [str(item).strip() for item in values if str(item).strip()]


def _source_path(root, pid, value):
    return _patient_source_dir(root, pid) / Path(str(value).replace("\\", "/")).name


def _cache_signature(radiology, pathology, root):
    digest = hashlib.sha256(PIPELINE_VERSION.encode())
    digest.update(radiology.to_csv(index=False).encode())
    digest.update(pathology.to_csv(index=False).encode())
    for _, row in radiology.iterrows():
        pid = str(row.get("patientID", ""))
        values = []
        for column in ["gland_path", "wp_cores_path", "existing_lesion_paths"]:
            values.extend(_path_items(row.get(column, "")))
        if not row.get("wp_cores_path", ""):
            values.append("wp_map.nii.gz")
        for value in values:
            path = _source_path(root, pid, value)
            try:
                stat = path.stat()
                marker = f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                marker = f"{path.name}:missing"
            digest.update(marker.encode())
    return digest.hexdigest()


def _result_cache_file(signature):
    cache_root = os.environ.get("RAPTOR_RESULT_CACHE")
    if not cache_root:
        return None
    folder = Path(cache_root).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"matching-{signature}.csv"


def _load_image(path, kind):
    image = nib.load(path)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError(f"Invalid 3-D {kind}: {path}")
    data = np.asanyarray(image.dataobj)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite {kind}: {path}")
    return image, data


def _same_grid(first, second):
    return first.shape == second.shape and np.allclose(
        first.affine, second.affine, rtol=0, atol=1e-4
    )


def _zone_pathology(pathology, pid):
    patient = pathology[pathology.patient_id.astype(str) == str(pid)]
    result = {}
    for _, row in patient.iterrows():
        zone = pd.to_numeric(row.get("zone_id"), errors="coerce")
        if pd.isna(zone):
            continue
        zone = int(zone)
        sampled = pd.to_numeric(row.get("samtaken"), errors="coerce") == 1
        cancer = sampled and pd.to_numeric(row.get("zprescancer"), errors="coerce") == 1
        primary = pd.to_numeric(row.get("zprimgleason"), errors="coerce")
        secondary = pd.to_numeric(row.get("zsecondgleason"), errors="coerce")
        pair = None if pd.isna(primary) or pd.isna(secondary) else (int(primary), int(secondary))
        result[zone] = {
            "zone": str(row.get("zone", "")), "sampled": bool(sampled),
            "cancer": bool(cancer), "pair": pair,
        }
    return result


def _summarize(counts, pathology):
    details, graded = {}, []
    incomplete = positive = sampled = False
    for zone in sorted(counts):
        record = pathology.get(int(zone))
        if not record or not record["sampled"]:
            outcome, pair_text, incomplete = "unknown", None, True
        elif record["cancer"]:
            positive = sampled = True
            outcome, pair = "positive", record["pair"]
            pair_text = f"{pair[0]}+{pair[1]}" if pair in SCORES else None
            if pair_text:
                graded.append((SCORES[pair], int(zone), pair_text))
            else:
                incomplete = True
        else:
            sampled, outcome, pair_text = True, "negative", None
        details[int(zone)] = {
            "zone": record["zone"] if record else "", "outcome": outcome,
            "gleason": pair_text,
        }
    best = max((item[0] for item in graded), default=None)
    winners = [item for item in graded if item[0] == best]
    biopsy_outcome = (
        "positive in overlapping zone" if positive else
        "negative in sampled overlapping zones" if sampled and not incomplete else "unknown"
    )
    return {
        "biopsy_outcome": biopsy_outcome,
        "highest_observed_gleason_score": best if best is not None else "",
        "highest_observed_gleason_patterns": json.dumps(sorted({item[2] for item in winners})),
        "highest_grade_zone_ids": json.dumps(sorted(item[1] for item in winners)),
        "zone_pathology": json.dumps(details),
        "link_status": "partial biopsy data" if incomplete else "zone overlap",
    }


def _logical_path(root, pid, value):
    return str(_source_path(root, pid, value)) if str(value or "").strip() else ""


def _process_scan(pid, date, rows, pathology, root):
    owners, clara = {}, []
    for index, row in rows.iterrows():
        for value in _path_items(row.get("existing_lesion_paths", "")):
            owners.setdefault(value, []).append((index, row))
        for value in _path_items(row.get("clara_lesion_path", "")):
            if value not in clara:
                clara.append(value)
    if not owners:
        return []

    gland_values = {str(value).strip() for value in rows.get("gland_path", []) if str(value).strip()}
    gland_path, gland_image, sectors, setup_error = "", None, None, None
    if len(gland_values) != 1:
        setup_error = "Missing or conflicting gland mask"
    else:
        gland_path = patient_mri_file(root, pid, next(iter(gland_values)))
        try:
            gland_image, gland_data = _load_image(gland_path, "gland mask")
            gland = gland_data > 0
            if not gland.any():
                raise ValueError("Whole-prostate mask is empty")
            zone_values = {str(value).strip() for value in rows.get("wp_cores_path", []) if str(value).strip()}
            supplied = next(iter(zone_values)) if len(zone_values) == 1 else "wp_map.nii.gz"
            zone_path = patient_mri_file(root, pid, supplied)
            if zone_path.is_file():
                zone_image, zone_data = _load_image(zone_path, "systematic-biopsy sector mask")
                if not _same_grid(zone_image, gland_image):
                    raise ValueError("Gland and systematic-biopsy masks use different grids")
                sectors = np.rint(zone_data).astype(np.uint8)
                values = np.unique(sectors[sectors > 0])
                if not values.size or not np.isin(values, np.arange(1, 21)).all():
                    raise ValueError("Invalid systematic-biopsy sector labels")
            else:
                sectors = label_native(gland, nib.aff2axcodes(gland_image.affine), "set1")
        except Exception as error:
            setup_error = str(error)

    zone_records, results = _zone_pathology(pathology, pid), []
    # Clara masks are metadata for this PROMIS matching output; do not read or
    # copy them during the matching run.
    clara_paths = [_logical_path(root, pid, item) for item in clara]
    for lesion_value, references in owners.items():
        _, representative = references[0]
        lesion_path = patient_mri_file(root, pid, lesion_value)
        linked = len(references) == 1 and len(_path_items(representative.get("existing_lesion_paths", ""))) == 1
        record = {
            "ptid": str(pid), "scandate": str(date),
            "lesion_id": lesion_path.name + "-" + hashlib.sha256(str(lesion_path).encode()).hexdigest()[:10],
            "contour_source": "PROMIS", "lesion_mask_path": str(lesion_path),
            "clara_lesion_path": json.dumps(clara_paths), "pathology_csv": f"bundled:{pid}",
            "report_link_status": "unique row and contour" if linked else "ambiguous report row",
            "rad_csv_records": json.dumps([int(index) + 2 for index, _ in references]),
            "biopsy_outcome": "unknown", "link_status": setup_error or "",
            "gland_path": str(gland_path), "wp_cores_path": "in-memory modified Barzell sectors",
        }
        for column in ["t2_path", "dwi_path", "adc_path"]:
            record[column] = _logical_path(root, pid, representative.get(column, ""))
        if linked:
            for column in REPORT_COLS:
                record[column] = str(representative.get(column, ""))
        if not setup_error:
            try:
                lesion_image, lesion_data = _load_image(lesion_path, "lesion mask")
                if not _same_grid(lesion_image, gland_image):
                    raise ValueError("Lesion and gland masks use different grids")
                foreground = lesion_data > 0
                if not foreground.any():
                    raise ValueError("Lesion mask is empty")
                counts = np.bincount(sectors[foreground].astype(np.int16), minlength=21)
                overlap = {zone: int(counts[zone]) for zone in range(1, 21) if counts[zone]}
                if not overlap:
                    raise ValueError("Contour outside systematic-biopsy sectors")
                maximum = max(overlap.values())
                record.update({
                    "wp_zone": json.dumps(sorted(overlap)), "zone_overlap_voxels": json.dumps(overlap),
                    "outside_zone_voxels": int(counts[0]),
                    "dominant_zone_ids": json.dumps(sorted(zone for zone, count in overlap.items()
                                                          if count == maximum)),
                })
                record.update(_summarize(overlap, zone_records))
            except Exception as error:
                record["link_status"] = str(error)
        results.append(record)
    return results


def run_pipeline(radiology, pathology, root):
    """Match PROMIS contours to modified-Barzell sectors without notebook/temp files."""
    root = Path(root).resolve()
    if radiology is None or radiology.empty or pathology is None or pathology.empty:
        raise ValueError("Radiology and pathology data are required")
    required = {"patientID", "scandate", "gland_path", "existing_lesion_paths"}
    if not required <= set(radiology):
        raise ValueError("Missing radiology columns: " + ", ".join(sorted(required - set(radiology))))
    valid_ids = radiology.patientID.astype(str).map(lambda value: bool(re.fullmatch(r"P-[0-9]+", value)))
    if not valid_ids.all():
        raise ValueError("Invalid PROMIS patient ID")

    signature = _cache_signature(radiology, pathology, root)
    cache_file = _result_cache_file(signature)
    if cache_file and cache_file.is_file():
        return pd.read_csv(cache_file, dtype=str, keep_default_na=False)

    groups = [(str(pid), str(date), rows) for (pid, date), rows in
              radiology.groupby([radiology.patientID.astype(str), radiology.scandate.astype(str)], sort=False)]
    worker_count = max(1, min(int(os.environ.get("RAPTOR_PIPELINE_WORKERS", "4")), len(groups)))
    records = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_process_scan, pid, date, rows, pathology, root)
                   for pid, date, rows in groups]
        for future in as_completed(futures):
            records.extend(future.result())
    result = pd.DataFrame(records).fillna("")
    if not result.empty:
        result = result.sort_values(["ptid", "scandate", "lesion_id"]).reset_index(drop=True)
    if cache_file:
        temporary = cache_file.with_name(cache_file.name + ".partial")
        result.to_csv(temporary, index=False)
        os.replace(temporary, cache_file)
    return result
