from pathlib import Path
import pandas as pd
import streamlit as st
from viewer import viewer
from benchmarks import metrics
from integration import read_csv,pathology_files,normalize_fusion,patient_summary
st.set_page_config(page_title='RAPTOR',layout='wide')
root=Path(__file__).parent
if (root/'assets/logo.png').exists():st.image(str(root/'assets/logo.png'),width=180)
st.title('RAPTOR | AI model validation')
st.caption('Research prototype · PROMIS radiology–pathology correlation')
st.header('1. Import notebook data')
a,b,c=st.columns(3)
with a: rf=st.file_uploader('Radiology CSV',type='csv')
with b: pf=st.file_uploader('Pathology CSVs or ZIP',type=['csv','zip'],accept_multiple_files=True)
with c: lf=st.file_uploader('In-house validation CSV (optional)',type='csv')
rad=None; zones=pd.DataFrame(); fusion=None
if rf:
    try:
        rad=read_csv(rf)
        if not {'patientID','scandate'}<=set(rad):raise ValueError('Expected patientID and scandate')
        st.write(f'{len(rad)} radiology records · {rad.patientID.nunique()} patients');st.dataframe(rad)
    except Exception as e:st.error(str(e));rad=None
if pf:
    try:zones=pathology_files(pf);st.write(f'{len(zones)} biopsy zone records');st.dataframe(zones)
    except Exception as e:st.error(str(e))
st.caption('Run PROMIS_lesion_fusion.ipynb in Colab with the MRI and zone masks. Upload its output below; raw zone reports alone cannot establish lesion-level correspondence.')
f=st.file_uploader('Colab output: lesion_rad_path.csv',type='csv')
if f:
    try:fusion=normalize_fusion(read_csv(f));st.dataframe(fusion);st.download_button('Export integrated results',fusion.to_csv(index=False),'integrated.csv')
    except Exception as e:st.error(str(e))
st.header('2. Interactive imaging')
viewer(fusion,zones)
st.header('3. AI model validation')
if fusion is not None:
    st.write('Reference contour outcomes by source');st.dataframe(pd.crosstab(fusion.contour_source,fusion.biopsy_outcome))
    st.caption('Fusion output describes overlapping biopsy zones, not independent binary AI predictions. These counts are not sensitivity or specificity.')
endpoint=st.radio('Endpoint',['any_cancer','csPCa_GG2plus'])
st.caption('Provide independently matched predictions and reference labels, one row per patient, scan, lesion and condition. Unknown labels are excluded.')
fields=['patient_id','scandate','lesion_id','prediction','reference','endpoint','source','condition']
st.download_button('Validation CSV template',pd.DataFrame(columns=fields).to_csv(index=False),'validation_template.csv')
vf=st.file_uploader('AI predictions with matched reference labels',type='csv')
for label,file in [('AI predictions',vf),('In-house dataset',lf)]:
    if not file:continue
    try:
        d=read_csv(file)
        if not set(fields)<=set(d):raise ValueError('Required columns: '+', '.join(fields))
        d=d[d.endpoint==endpoint]
        if d.duplicated(fields[:3]+['condition']).any():raise ValueError('Duplicate lesion/condition')
        for source,g in d.groupby('source'):
            st.write(label+' — '+source)
            if source!='histopathology_reference':st.caption('Agreement only; not established histopathological ground truth.')
            out=pd.DataFrame([dict(condition=k,**metrics(x)) for k,x in g.groupby('condition')]);st.dataframe(out)
    except Exception as e:st.error(str(e))
with st.expander('Published multicenter radiologist benchmark'):
    st.markdown('[Selected benchmark study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11899360/)')
    st.caption('External contextual comparison only. Confirm endpoint, threshold and reference standard; numerical values not yet verified.')
    h=st.file_uploader('Published benchmark CSV (optional)',type='csv')
    if h:st.dataframe(read_csv(h))
