from pathlib import Path
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to


ALLOW_DIFFERENT_GRIDS = False
BUILD_MISSING_ZONE_MASKS = True
BIOPSY_SCAN_DATE = {}
import os
import tempfile
# Fraction of z extent assigned to apex and y extent assigned to anterior.
PRESETS = {"set1": (0.5, 0.6), "set2": (0.6, 0.5), "set3": (0.6, 0.6)}


def label_lps(gland, preset="set1"):
    """Apply the published cuts on a mask with increasing L, P, S axes."""
    xyz = np.nonzero(gland)
    if not xyz[0].size:
        raise ValueError("Whole-prostate mask is empty")
    lo = [int(v.min()) for v in xyz]
    hi = [int(v.max()) for v in xyz]
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    apex, anterior = PRESETS[preset]
    zcut = round(apex * (z1 - z0) + z0)
    ycut = round(anterior * (y1 - y0) + y0)
    xr = round(0.15 * (x1 - x0) + x0)
    xl = round(x1 - 0.15 * (x1 - x0))

    # Each interval includes both endpoints, as in the curator implementation.
    boxes = {12: (x0, xr, y0, y1, z0, z1), 11: (xl, x1, y0, y1, z0, z1)}
    bands = [
        (y0, ycut, [9, 3, 1, 7], [0.25, 0.25, 0.25, 0.25]),
        (ycut, y1, [19, 15, 5, 13, 17], [0.25, 0.2, 0.1, 0.2, 0.25]),
    ]
    for ymin, ymax, apex_ids, widths in bands:
        previous = xr
        for i, apex_id in enumerate(apex_ids):
            end = round(sum(widths[:i + 1]) * (xl - xr) + xr)
            boxes[apex_id] = (previous, end, ymin, ymax, z0, zcut)
            boxes[apex_id + 1] = (previous, end, ymin, ymax, zcut + 1, z1)
            previous = end

    labels = np.zeros(gland.shape, dtype=np.uint8)
    # Lower zone IDs win ties at shared edges, matching first-hit lookup.
    for zone_id in range(20, 0, -1):
        xa, xb, ya, yb, za, zb = boxes[zone_id]
        labels[xa:xb+1, ya:yb+1, za:zb+1] = zone_id
    labels[~gland] = 0
    if not np.array_equal(labels != 0, gland):
        raise RuntimeError("Zone foreground differs from input gland")
    return labels


def label_native(gland, codes, preset):
    """Orient to template axes and undo that permutation and those flips."""
    pairs = ("LR", "PA", "SI")
    order = []
    flips = []
    for axis, pair in enumerate(pairs):
        matches = [i for i, code in enumerate(codes) if code in tuple(pair)]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous voxel axis directions: {codes}")
        source = matches[0]
        order.append(source)
        if codes[source] != pair[0]:
            flips.append(axis)
    oriented = np.flip(gland.transpose(order), axis=tuple(flips))
    labeled = label_lps(oriented, preset)
    return np.flip(labeled, axis=tuple(flips)).transpose(np.argsort(order))


def create_mask(source, destination, preset):
    import nibabel as nib

    if source.resolve() == destination.resolve():
        raise ValueError("Choose an output filename different from the WP mask")
    suffix = ".nii.gz" if destination.name.lower().endswith(".nii.gz") else destination.suffix.lower()
    if suffix not in (".nii", ".nii.gz"):
        raise ValueError("Output must end with .nii or .nii.gz")
    image = nib.load(source)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or len(image.shape) != 3:
        raise ValueError("Expected a 3D NIfTI whole-prostate mask")
    sform, scode = image.get_sform(coded=True)
    qform, qcode = image.get_qform(coded=True)
    if not (scode or qcode):
        raise ValueError("The mask needs a valid sform or qform to identify patient left/right")
    if not np.all(np.isfinite(image.affine)) or np.linalg.matrix_rank(image.affine[:3, :3]) != 3:
        raise ValueError("Invalid NIfTI spatial transform")
    if scode and qcode and nib.aff2axcodes(sform) != nib.aff2axcodes(qform):
        raise ValueError("sform and qform disagree on axis directions; verify the source header")
    data = np.asanyarray(image.dataobj)
    if data.dtype.kind not in "buif" or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Expected finite, nonnegative mask values")
    foreground = data > 0
    if not foreground.any() or np.min(data[foreground]) != np.max(data[foreground]):
        raise ValueError("Expected a nonempty whole-prostate mask with one foreground value")
    labels = label_native(foreground, nib.aff2axcodes(image.affine), preset)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0, 0.0)
    header.set_intent("label", name="PROMIS zones")
    header["cal_min"], header["cal_max"] = 0, 20
    # With no affine override, NiBabel writes the original coded transforms.
    out = type(image)(labels, None, header=header)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        nib.save(out, tmp_path)
        check = nib.load(tmp_path)
        if (check.shape != image.shape or not np.allclose(check.affine, image.affine)
                or not np.array_equal(np.asanyarray(check.dataobj), labels)):
            raise RuntimeError("Saved NIfTI failed grid or label verification")
        os.replace(tmp_path, destination)
    finally:
        tmp_path.unlink(missing_ok=True)
    present = set(int(z) for z in np.unique(labels) if z)
    missing = sorted(set(range(1, 21)) - present)
    print(f"{destination}: {len(present)}/20 zones represented ({preset}).")
    if missing:
        print("Zones with no gland voxels:", ", ".join(map(str, missing)))
HEADERS = """ptid scandate lesion_id contour_source wp_zone dominant_zone_ids zone_overlap_voxels
outside_zone_voxels biopsy_outcome highest_observed_gleason_score
highest_observed_gleason_patterns highest_grade_zone_ids zone_pathology link_status
report_link_status rad_csv_records VisitCycle FormCycle RepeatNumber les_all les_zone
les_t2 les_d les_adc t2_path dwi_path adc_path gland_path wp_cores_path
lesion_mask_path clara_lesion_path pathology_csv""".split()
IMAGE_COLS = ["t2_path", "dwi_path", "adc_path", "gland_path", "wp_cores_path"]
REPORT_COLS = ["VisitCycle", "FormCycle", "RepeatNumber", "les_all", "les_zone", "les_t2", "les_d", "les_adc"]
# Direct pattern-pair lookup. Keep equal numeric scores visible, including 3+4 and 4+3.
SCORES = {"3+3": 6, "3+4": 7, "4+3": 7, "3+5": 8, "4+4": 8,
          "5+3": 8, "4+5": 9, "5+4": 9, "5+5": 10}

def records(file, required):
    with file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if set(required) - set(cols) or len(set(cols)) != len(cols):
            raise ValueError(f"{file}: check headers; missing {set(required)-set(cols)} or duplicates")
        for i, r in enumerate(reader, 1):
            if None in r or None in r.values():
                raise ValueError(f"{file}, record {i}: wrong field count")
            yield i, {k:v.strip() for k,v in r.items()}

def image_path(s):
    return str((IMAGE_ROOT / Path(s).expanduser()).resolve()) if s else ""

def path_list(s):
    if not s:
        return []
    if s.startswith("["):
        try:
            items = json.loads(s)
        except json.JSONDecodeError:
            items = ast.literal_eval(s)
    else:
        items = [s]
    if not isinstance(items, list) or not all(isinstance(x,str) and x.strip() for x in items):
        raise ValueError(f"Invalid contour path list: {s}")
    return sorted({image_path(x.strip()) for x in items})

def image(file):
    img = nib.load(file)
    if not (img.header["sform_code"] or img.header["qform_code"]):
        raise ValueError(f"Missing spatial transform: {file}")
    if not np.isfinite(img.affine).all() or np.linalg.matrix_rank(img.affine[:3,:3]) != 3:
        raise ValueError(f"Invalid affine: {file}")
    return img

def mask_array(img, kind):
    a = np.asanyarray(img.dataobj)
    if a.ndim != 3 or not np.isfinite(a).all() or not a.any() or a.min() < 0:
        raise ValueError(f"Expected nonempty 3-D {kind} mask")
    values = np.unique(a[a > 0])
    if kind == "zone" and (not np.isin(values, range(1,21)).all() or list(values)==[1]):
        raise ValueError("Expected PROMIS zone IDs, found binary gland or invalid labels")
    if kind == "lesion" and len(values) != 1:
        raise ValueError("Expected one binary lesion per reference file")
    return a

def on_grid(source, target):
    if source.header.get_xyzt_units()[0] != target.header.get_xyzt_units()[0]:
        raise ValueError("Spatial units differ")
    if source.shape[:3] == target.shape[:3] and np.allclose(source.affine,target.affine,rtol=0,atol=1e-4):
        return np.asanyarray(source.dataobj)
    if not ALLOW_DIFFERENT_GRIDS:
        raise ValueError("Different voxel grids; verify registration before enabling resampling")
    return np.asanyarray(resample_from_to(source,(target.shape[:3],target.affine),order=0).dataobj)

@lru_cache(maxsize=2)
def zone_image(path):
    z = image(path)
    mask_array(z,"zone")
    return z

@lru_cache(maxsize=16)
def biopsy(path):
    result = {}
    for i,r in records(Path(path), ["zone","zone_id","samtaken","zprescancer","zprimgleason","zsecondgleason"]):
        if r["zone"].casefold()=="summary":
            continue
        z = int(r["zone_id"])
        if not 1 <= z <= 20 or z in result:
            raise ValueError(f"{path}: invalid/duplicate zone at record {i}")
        result[z] = r
    return result

def summarize(counts, zones):
    details, grades = {}, defaultdict(list)
    for z in sorted(counts):
        r = zones.get(z,{})
        flag = r.get("zprescancer") if r.get("samtaken")=="1" else None
        outcome = {"1":"positive","0":"negative"}.get(flag,"unknown")
        pair = f"{r.get('zprimgleason','')}+{r.get('zsecondgleason','')}"
        score = SCORES.get(pair) if outcome=="positive" else None
        if score:
            grades[score].append((z,pair))
        details[z] = dict(zone=r.get("zone",""), outcome=outcome, gleason=pair if score else None)
    outcomes = [r["outcome"] for r in details.values()]
    incomplete = any(r["outcome"]=="unknown" or (r["outcome"]=="positive" and not r["gleason"])
                     for r in details.values())
    best = max(grades, default=None)
    winners = grades.get(best,[])
    return dict(biopsy_outcome="positive in overlapping zone" if "positive" in outcomes else
                "negative in sampled overlapping zones" if outcomes and not incomplete else "unknown",
                highest_observed_gleason_score=best,
                highest_observed_gleason_patterns=json.dumps(sorted({p for _,p in winners})) if winners else "",
                highest_grade_zone_ids=json.dumps([z for z,_ in winners]) if winners else "",
                zone_pathology=json.dumps(details), link_status="partial biopsy data" if incomplete else "zone overlap")

def fuse():
    zone_image.cache_clear()
    biopsy.cache_clear()
    groups, dates = defaultdict(list), defaultdict(set)
    zone_sources = defaultdict(set)
    for i,r in records(RAD_CSV,["patientID","scandate","existing_lesion_paths","clara_lesion_path",*IMAGE_COLS]):
        pid,date = r["patientID"],r["scandate"]
        if not pid or not date or "/" in pid or "\\" in pid:
            raise ValueError(f"Check patientID and scandate at record {i}")
        for k in IMAGE_COLS:
            r[k] = image_path(r[k])
        if not r["wp_cores_path"]:
            base = image_path(r.get("mri_base_path","")) or (str(Path(r["t2_path"]).parent) if r["t2_path"] else "")
            r["wp_cores_path"] = str(Path(base)/"wp_map.nii.gz") if base else ""
        if r["wp_cores_path"] and r["gland_path"]:
            zone_sources[r["wp_cores_path"]].add((pid,date,r["gland_path"]))
        for k in ["existing_lesion_paths","clara_lesion_path"]:
            r[k] = path_list(r[k])
        groups[pid,date].append((i,r))
        dates[pid].add(date)

    output,audit = [],[]
    for (pid,date),rows in groups.items():
        owners = defaultdict(list)
        ai = sorted({p for _,r in rows for p in r["clara_lesion_path"]})
        for i,r in rows:
            if not r["existing_lesion_paths"]:
                audit.append([pid,date,i,"No reference contour listed"])
            for p in r["existing_lesion_paths"]:
                owners[p].append((i,r))
        for p,refs in owners.items():
            i,r = refs[0]
            linked = len(refs)==1 and len(r["existing_lesion_paths"])==1
            pathfile = PATH_DIR / ((pid if pid.startswith("P-") else "P-"+pid)+".csv")
            out = dict(ptid=pid,scandate=date,lesion_id=Path(p).name+"-"+hashlib.sha256(p.encode()).hexdigest()[:10],
                       contour_source="AI" if p in ai else "Not AI",
                       lesion_mask_path=p,clara_lesion_path=json.dumps(ai),pathology_csv=str(pathfile),
                       report_link_status="unique row and contour" if linked else "ambiguous report row",
                       rad_csv_records=json.dumps([n for n,_ in refs]),biopsy_outcome="unknown")
            out.update({k:r.get(k,"") for k in REPORT_COLS} if linked else {})
            out.update({k:r[k] if len({v[k] for _,v in refs})==1 else "" for k in IMAGE_COLS})
            try:
                zp = out["wp_cores_path"]
                if not zp or len(zone_sources[zp])>1:
                    raise ValueError("Missing, conflicting or shared zone-mask destination")
                if not Path(zp).is_file() and BUILD_MISSING_ZONE_MASKS:
                    if not out["gland_path"]:
                        raise ValueError("Missing gland_path to build zone mask")
                    create_mask(Path(out["gland_path"]),Path(zp),"set1")
                src = image(p)
                foreground = mask_array(src,"lesion") > 0
                labels = on_grid(zone_image(zp),src)[foreground].astype(int)
                counts = Counter(labels.tolist())
                out["outside_zone_voxels"] = counts.pop(0,0)
                if not counts:
                    raise ValueError("Contour outside zone mask")
                out.update(wp_zone=json.dumps(sorted(counts)),zone_overlap_voxels=json.dumps(dict(sorted(counts.items()))),
                           dominant_zone_ids=json.dumps(sorted(z for z in counts if counts[z]==max(counts.values()))))
                if len(dates[pid])>1 and BIOPSY_SCAN_DATE.get(pid)!=date:
                    raise ValueError("Biopsy scan date requires confirmation")
                out.update(summarize(counts,biopsy(str(pathfile))))
            except (OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
                out["link_status"] = str(exc)
            output.append(out)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    data = pd.DataFrame(output,columns=HEADERS)
    data["highest_observed_gleason_score"] = data["highest_observed_gleason_score"].astype("Int64")
    data.to_csv(OUTPUT/"lesion_rad_path.csv",index=False)
    data.to_excel(OUTPUT/"lesion_rad_path.xlsx",index=False,engine="openpyxl")
    pd.DataFrame(audit,columns=["ptid","scandate","rad_csv_record","reason"]).to_csv(OUTPUT/"unmapped_report_rows.csv",index=False)
    print(f"{len(data)} reference lesions; {len(audit)} report rows without contours. Output: {OUTPUT}")
    return data