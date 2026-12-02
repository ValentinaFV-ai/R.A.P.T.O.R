from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import ast
import hashlib
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy.ndimage import label as connected_components

from fusion_algorithm import label_native
from fast_pipeline import patient_mri_file
from pipeline import mri_root


CDR_VERSION = "cdr-v3-image-inventory"


def _paths(value):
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
    return [str(value).strip() for value in values if str(value).strip()]


def _grade_group(primary, secondary):
    try:
        pair = int(float(primary)), int(float(secondary))
    except (TypeError, ValueError):
        return None
    return {
        (3, 3): 1,
        (3, 4): 2,
        (4, 3): 3,
        (4, 4): 4,
        (3, 5): 4,
        (5, 3): 4,
        (4, 5): 5,
        (5, 4): 5,
        (5, 5): 5,
    }.get(pair)


def _zone_grade_groups(pathology, patient_id):
    patient = pathology[pathology.patient_id.astype(str) == str(patient_id)]
    result = {}
    for _, row in patient.iterrows():
        try:
            zone = int(float(row.get("zone_id")))
        except (TypeError, ValueError):
            continue
        sampled = pd.to_numeric(row.get("samtaken"), errors="coerce") == 1
        cancer = pd.to_numeric(row.get("zprescancer"), errors="coerce") == 1
        group = _grade_group(row.get("zprimgleason"), row.get("zsecondgleason"))
        result[zone] = group if sampled and cancer and group is not None else 0
    return result


def _aligned_mask(path, target):
    image = nib.load(path)
    shape,affine=target
    if image.shape==shape and np.allclose(image.affine,affine,rtol=0,atol=1e-4):
        array=np.asanyarray(image.dataobj)>0
    else:
        array = np.asanyarray(resample_from_to(image, target, order=0).dataobj) > 0
    return array


def _overlap_grade(mask, sectors, zone_grades):
    ids = np.unique(sectors[mask])
    return max((zone_grades.get(int(zone), 0) for zone in ids if zone), default=0)


def _image_inventory(radiology, app_root):
    """Invalidate persisted results when the MRI root or relevant files change."""
    root = mri_root(Path(app_root))
    markers = [str(root)]
    for _, row in radiology.iterrows():
        patient_id = str(row.get("patientID", ""))
        values = []
        for column in ("gland_path", "existing_lesion_paths", "clara_lesion_path"):
            values.extend(_paths(row.get(column, "")))
        for value in values:
            path = root / patient_id / Path(str(value).replace("\\", "/")).name
            try:
                stat = path.stat()
                marker = f"{patient_id}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                marker = f"{patient_id}/{path.name}:missing"
            markers.append(marker)
    return "\n".join(sorted(set(markers)))


def _patient_records(patient_id,rows,pathology,app_root):
    records = []
    gland_paths = {patient_mri_file(Path(app_root), patient_id, value)
                   for value in rows.gland_path.astype(str) if value.strip()}
    if len(gland_paths) != 1:return records
    gland_path = next(iter(gland_paths))
    if not gland_path.is_file():return records
    gland_image = nib.load(gland_path);gland = np.asanyarray(gland_image.dataobj) > 0
    if not gland.any():return records
    sectors = label_native(gland, nib.aff2axcodes(gland_image.affine), "set1")
    target = (gland_image.shape, gland_image.affine)
    zone_grades = _zone_grade_groups(pathology, patient_id)
    promis_paths=[]
    for value in rows.existing_lesion_paths.astype(str):
        for item in _paths(value):
            path=patient_mri_file(Path(app_root),patient_id,item)
            if path not in promis_paths:promis_paths.append(path)
    promis=[]
    for path in promis_paths:
        if not path.is_file():continue
        mask=_aligned_mask(path,target)
        if not mask.any():continue
        group=_overlap_grade(mask,sectors,zone_grades);promis.append((mask,group,path.name))
        records.append(dict(patient_id=patient_id,source="PROMIS",lesion_id=path.name,grade_group=group))
    clara_paths=[]
    for value in rows.clara_lesion_path.astype(str):
        for item in _paths(value):
            path=patient_mri_file(Path(app_root),patient_id,item)
            if path not in clara_paths:clara_paths.append(path)
    lesion_number=0
    for path in clara_paths:
        if not path.is_file():continue
        foreground=_aligned_mask(path,target)
        components,count=connected_components(foreground,structure=np.ones((3,3,3),dtype=np.uint8))
        for component in range(1,count+1):
            lesion_number+=1;mask=components==component;group=_overlap_grade(mask,sectors,zone_grades)
            for promis_mask,promis_group,_ in promis:
                if np.any(mask & promis_mask):group=max(group,promis_group)
            records.append(dict(patient_id=patient_id,source="Clara",
                                lesion_id=f"{path.name}:component-{lesion_number}",grade_group=group))
    return records


def lesion_level_cdr(radiology, pathology, app_root):
    signature=hashlib.sha256((CDR_VERSION+radiology.to_csv(index=False)+pathology.to_csv(index=False)+
                              _image_inventory(radiology,app_root)).encode()).hexdigest()
    cache_root=os.environ.get('RAPTOR_RESULT_CACHE');summary_file=lesion_file=None
    if cache_root:
        folder=Path(cache_root).expanduser().resolve();folder.mkdir(parents=True,exist_ok=True)
        summary_file=folder/f'cdr-summary-{signature}.csv';lesion_file=folder/f'cdr-lesions-{signature}.csv'
        if summary_file.is_file() and lesion_file.is_file():
            return (pd.read_csv(summary_file,keep_default_na=False),
                    pd.read_csv(lesion_file,keep_default_na=False))
    sampled = pathology[pd.to_numeric(pathology.samtaken, errors="coerce") == 1]
    eligible = set(sampled.patient_id.astype(str));groups=[]
    for patient_id,rows in radiology.groupby(radiology.patientID.astype(str),sort=True):
        if patient_id in eligible:groups.append((patient_id,rows))
    records=[];workers=max(1,min(int(os.environ.get('RAPTOR_PIPELINE_WORKERS','4')),len(groups)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures=[executor.submit(_patient_records,pid,rows,pathology,app_root) for pid,rows in groups]
        for future in as_completed(futures):records.extend(future.result())

    lesions = pd.DataFrame(records, columns=["patient_id", "source", "lesion_id", "grade_group"])
    if not lesions.empty:lesions=lesions.sort_values(['patient_id','source','lesion_id']).reset_index(drop=True)
    eligible_rows=radiology[radiology.patientID.astype(str).isin(eligible)]
    expected_promis=sum(len(_paths(value)) for value in eligible_rows.existing_lesion_paths.astype(str))
    loaded_promis=int((lesions.source=='PROMIS').sum()) if not lesions.empty else 0
    if expected_promis and loaded_promis==0:
        raise FileNotFoundError(
            f"The manifest lists {expected_promis} PROMIS lesions, but none could be loaded from "
            f"{mri_root(Path(app_root))}. Place PROMIS_lesion_masks_first30.zip under data/PROMIS, "
            f"update fast_pipeline.py and Launch_RAPTOR_Colab.ipynb, then rerun the launcher."
        )
    summaries = []
    for source in ["Clara", "PROMIS"]:
        grades = lesions.loc[lesions.source == source, "grade_group"]
        for endpoint, threshold in [("Any cancer (GG≥1)", 1), ("csPCa (GG≥2)", 2)]:
            detected = int((grades >= threshold).sum())
            total = int(len(grades))
            summaries.append(dict(source=source, endpoint=endpoint, detected=detected,
                                  total_lesions=total,
                                  cdr_percent=100 * detected / total if total else None))
    summary=pd.DataFrame(summaries)
    if summary_file:
        summary.to_csv(summary_file,index=False);lesions.to_csv(lesion_file,index=False)
    return summary, lesions
