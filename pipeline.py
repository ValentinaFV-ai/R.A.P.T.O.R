from pathlib import Path
import tempfile, json, ast, re, runpy
import pandas as pd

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
            folder=root/'data'/'MRI'/pid
            if pid=='P-10104751' and not folder.exists(): folder=root/'data'/'example_case'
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
