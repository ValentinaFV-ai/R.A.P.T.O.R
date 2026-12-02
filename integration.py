import io,zipfile,json
from pathlib import PurePosixPath
import pandas as pd

def read_csv(f):
    return pd.read_csv(f,dtype=str,keep_default_na=False,encoding='utf-8-sig')
def pathology_files(files):
    frames=[]
    for f in files:
        if f.name.lower().endswith('.zip'):
            with zipfile.ZipFile(f) as z:
                for x in z.infolist():
                    if x.filename.lower().endswith('.csv') and 'Pathology_reports/' in x.filename and x.file_size<10_000_000:
                        frames.append(zone_frame(read_csv(io.BytesIO(z.read(x))),x.filename))
        else: frames.append(zone_frame(read_csv(f),f.name))
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
def zone_frame(d,name):
    if not {'zone_id','samtaken','zprescancer'}<=set(d): raise ValueError('Expected PROMIS zone pathology columns: '+name)
    d=d.copy();d['patient_id']=PurePosixPath(name).stem;return d

def normalize_fusion(d):
    required={'ptid','scandate','lesion_id','biopsy_outcome','contour_source','lesion_mask_path'}
    if not required<=set(d):raise ValueError('Missing fusion columns: '+str(required-set(d)))
    d=d.rename(columns={'ptid':'patient_id'}).copy()
    if d.duplicated(['patient_id','scandate','lesion_id']).any():raise ValueError('Duplicate fusion lesion identifiers')
    d['source']='overlapping biopsy zones';d['gleason']=d.get('highest_observed_gleason_patterns','');d['report']=d.biopsy_outcome.map({'positive in overlapping zone':'Cancer reported in overlapping sampled zones','negative in sampled overlapping zones':'No cancer reported in overlapping sampled zones','positive':'Cancer reported in overlapping sampled zones','negative':'No cancer reported in overlapping sampled zones','unknown':'Unknown'}).fillna('Unknown')
    return d

def patient_summary(zones,pid):
    if zones.empty:return None
    d=zones[zones.patient_id==pid]; s=d[pd.to_numeric(d.samtaken,errors='coerce')==1]; c=pd.to_numeric(s.zprescancer,errors='coerce')
    if s.empty:return None
    if (c==1).any():return 'Patient biopsy: cancer reported; lesion match unavailable'
    if (c==0).all():return 'Patient biopsy: no cancer reported in sampled zones | Gleason: not applicable'
    return 'Patient biopsy: incomplete results'
