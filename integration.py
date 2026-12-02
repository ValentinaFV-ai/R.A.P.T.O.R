import io,zipfile,json
from pathlib import PurePosixPath
import pandas as pd
import re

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
        else:
            name=f.name
            parent=getattr(f,'parent',None)
            if name.lower()=='biopsy_template.csv' and parent is not None and parent.name.startswith('P-'):
                name=parent.name+'.csv'
            frames.append(zone_frame(read_csv(f),name))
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

def grade_group_distribution(zones):
    """Return one highest documented biopsy Grade Group per patient, or benign."""
    labels=['Benign','GG1','GG2','GG3','GG4','GG5']; observed=[]
    required={'patient_id','samtaken','zprescancer','zprimgleason','zsecondgleason'}
    if zones is None or zones.empty or not required<=set(zones):
        return pd.DataFrame(columns=['Gleason Grade','Number'])
    for _,patient in zones.groupby(zones.patient_id.astype(str)):
        sampled=patient[pd.to_numeric(patient.samtaken,errors='coerce')==1]
        if sampled.empty: continue
        positive=sampled[pd.to_numeric(sampled.zprescancer,errors='coerce')==1]
        if positive.empty:
            observed.append('Benign'); continue
        groups=[]
        for _,row in positive.iterrows():
            primary=pd.to_numeric(row.get('zprimgleason'),errors='coerce')
            secondary=pd.to_numeric(row.get('zsecondgleason'),errors='coerce')
            if pd.isna(primary) or pd.isna(secondary): continue
            pair=(int(primary),int(secondary))
            group={(3,3):1,(3,4):2,(4,3):3,(4,4):4,(3,5):4,(5,3):4,
                   (4,5):5,(5,4):5,(5,5):5}.get(pair)
            if group: groups.append(group)
        if groups: observed.append(f'GG{max(groups)}')
    if not observed:
        return pd.DataFrame(columns=['Gleason Grade','Number'])
    counts=pd.Series(observed).value_counts()
    return pd.DataFrame({'Gleason Grade':labels,'Number':[int(counts.get(x,0)) for x in labels]})

def pirads_distribution(radiology):
    """Find a recognized PI-RADS column and return counts for scores 1 through 5."""
    if radiology is None or radiology.empty:
        return pd.DataFrame(columns=['PI-RADS','Number'])
    candidates=[]
    for column in radiology.columns:
        normalized=re.sub(r'[^a-z0-9]','',str(column).lower())
        if normalized in {'pirads','piradsscore','piradsv2','piradsv21'} or normalized.startswith('pirads'):
            candidates.append(column)
    if not candidates:
        return pd.DataFrame(columns=['PI-RADS','Number'])
    values=[]
    for column in candidates:
        extracted=radiology[column].astype(str).str.extract(r'(?<!\d)([1-5])(?!\d)',expand=False)
        values.extend(pd.to_numeric(extracted,errors='coerce').dropna().astype(int).tolist())
    if not values:
        return pd.DataFrame(columns=['PI-RADS','Number'])
    counts=pd.Series(values).value_counts()
    return pd.DataFrame({'PI-RADS':[1,2,3,4,5],'Number':[int(counts.get(x,0)) for x in range(1,6)]})
