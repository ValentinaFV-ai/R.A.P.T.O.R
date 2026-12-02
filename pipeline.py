from pathlib import Path
import tempfile, json, ast, re, runpy
import pandas as pd

import os
import shutil

def mri_root(root):
    configured = os.environ.get("RAPTOR_MRI_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    root = Path(root)
    candidates = [
        root / "data" / "PROMIS",
        root / "data" / "PROMIS" / "MRI",
        root / "data" / "MRI",
    ]
    return next((path.resolve() for path in candidates
                 if (path / "P-10104751" / "t2.nii.gz").is_file()),
                candidates[0].resolve())


def patient_mri_dir(root, pid):
    source = mri_root(root) / pid
    folder = source

    # Colab's mounted Google Drive is convenient but slow for repeated reads of
    # compressed NIfTI files.  When a launcher supplies RAPTOR_LOCAL_MRI_CACHE,
    # copy only the selected patient to local disk on first use.  Subsequent
    # Streamlit reruns and analysis actions use the local copy automatically.
    cache_root = os.environ.get("RAPTOR_LOCAL_MRI_CACHE")
    if cache_root and source.is_dir():
        cached = Path(cache_root).expanduser().resolve() / pid
        if not cached.is_dir():
            cached.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, cached, dirs_exist_ok=True)
        folder = cached

    # Preserve the original bundled example as a
    # fallback when no external directory is configured.
    if (
        not os.environ.get("RAPTOR_MRI_ROOT")
        and pid == "P-10104751"
        and not folder.exists()
    ):
        folder = Path(root) / "data" / "example_case"

    return folder

def run_pipeline(rad, zones, root):
    root=Path(root).resolve()
    with tempfile.TemporaryDirectory(prefix="raptor-") as tmp:
        work=Path(tmp); d=rad.copy(); pathdir=work/'pathology'; pathdir.mkdir()
        for pid,g in zones.groupby('patient_id'):
            if not re.fullmatch(r'P-[0-9]+',str(pid)): continue
            g.drop(columns='patient_id').to_csv(pathdir/(pid+'.csv'),index=False)
        def resolve(pid, value):
            if not value: return ''
            name=Path(str(value).replace('\\','/')).name
            if not name.endswith(('.nii','.nii.gz')): return ''
            folder=patient_mri_dir(root, pid)
            return str(folder/name)
        for i,r in d.iterrows():
            pid=str(r['patientID'])
            if not re.fullmatch(r'P-[0-9]+',pid): raise ValueError('Invalid PROMIS patient ID')
            for col in ['t2_path','dwi_path','adc_path','gland_path']:
                d.loc[i,col]=resolve(pid,r.get(col,''))
            for col in ['existing_lesion_paths','clara_lesion_path']:
                v=r.get(col,''); items=ast.literal_eval(v) if v.startswith('[') else ([v] if v else [])
                d.loc[i,col]=json.dumps([resolve(pid,x) for x in items if resolve(pid,x)])
            date=str(r['scandate']); import hashlib
            key=hashlib.sha256(date.encode()).hexdigest()[:12]
            supplied=resolve(pid,r.get('wp_cores_path',''))
            d.loc[i,'wp_cores_path']=supplied if supplied and Path(supplied).is_file() else str(work/pid/key/'wp_map.nii.gz')
        csv=work/'radiology.csv'; d.to_csv(csv,index=False)
        ns=runpy.run_path(str(root/'fusion_algorithm.py'))
        fn=ns['fuse']; fn.__globals__.update(RAD_CSV=csv,PATH_DIR=pathdir,OUTPUT=work/'results',IMAGE_ROOT=root)
        result=fn().fillna('')
        return result
