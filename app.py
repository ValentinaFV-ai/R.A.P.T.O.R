from pathlib import Path
import os
import streamlit as st

st.set_page_config(page_title='RAPTOR',layout='wide')
root=Path(__file__).parent
MAX_DEMO_PATIENTS=30
if (root/'assets/logo.png').exists():st.image(str(root/'assets/logo.png'),width=600)

if 'raptor_demo' not in st.session_state:
    st.subheader('Choose a cancer imaging demo')
    st.caption('Select a workflow before any imaging data or analysis code is loaded.')
    prostate_choice,breast_choice,new_choice=st.columns(3)
    with prostate_choice:
        st.markdown('### Prostate cancer')
        st.write('PROMIS multiparametric MRI, Clara lesions, modified Barzell biopsy sectors and lesion-level CDR.')
        if st.button('Open prostate cancer demo',type='primary',use_container_width=True):
            st.session_state['raptor_demo']='prostate';st.rerun()
    with breast_choice:
        st.markdown('### Breast cancer')
        st.write('Duke DCE-MRI, radiologist lesion annotations and linked clinical/pathology features.')
        if st.button('Open breast cancer demo',use_container_width=True):
            st.session_state['raptor_demo']='breast';st.rerun()
    with new_choice:
        st.markdown('### Upload New Data')
        st.write('Profile a new manifest, remove validation overlap, view images, and develop matching rules.')
        if st.button('Open Upload New Data (beta)',use_container_width=True):
            st.session_state['raptor_demo']='new_data';st.rerun()
    st.stop()

demo_label={'prostate':'Prostate cancer demo','breast':'Breast cancer demo',
            'new_data':'Upload New Data (beta)'}[st.session_state['raptor_demo']]
demo_name,change_demo=st.columns([5,1])
with demo_name: st.caption(demo_label)
with change_demo:
    if st.button('Change demo',use_container_width=True):
        del st.session_state['raptor_demo'];st.rerun()
if st.session_state['raptor_demo']=='breast':
    from breast_app import breast_demo
    breast_demo(root)
    st.stop()
if st.session_state['raptor_demo']=='new_data':
    from new_data_app import new_data_demo
    new_data_demo(root)
    st.stop()

import hashlib
import pandas as pd
import plotly.graph_objects as go
from viewer import viewer
from benchmarks import metrics
from cdr_analysis import lesion_level_cdr
from integration import (read_csv,pathology_files,normalize_fusion,patient_summary,
                         grade_group_distribution,pirads_distribution)

rf=pf=lf=None
rad=None; zones=pd.DataFrame(); fusion=None
promis_root=Path(os.environ.get('RAPTOR_PROMIS_ROOT',root/'data/PROMIS')).expanduser()
radiology_candidates=[promis_root/'RAPTOR_first100_manifest.csv',root/'data/RAPTOR_first100_manifest.csv',
                      root/'data/PROMIS/RAPTOR_first100_manifest.csv',root/'data/PROMIS_OA_MRI_100.csv']
default_rad=next((path for path in radiology_candidates if path.is_file()),radiology_candidates[0])
if rf is not None or default_rad.exists():
    try:
        rad=read_csv(rf if rf is not None else default_rad)
        st.caption("Uploaded lesion-level datasheet" if rf is not None else "Bundled prostate lesion-level datasheet")
        if not {'patientID','scandate'}<=set(rad):raise ValueError('Expected patientID and scandate')
        demo_ids=list(dict.fromkeys(rad.patientID.astype(str)))[:MAX_DEMO_PATIENTS]
        rad=rad[rad.patientID.astype(str).isin(demo_ids)].copy()
        st.caption(f'Demo limited to the first {len(demo_ids)} patients for faster loading and analysis.')
        st.caption('Each row represents one lesion; repeated patient IDs are separate lesions on the same MRI. Scans without a provided lesion retain one row with an empty lesion path.')
    except Exception as e:st.error(str(e));rad=None
pathology_tables=[promis_root/'RAPTOR_prostate_first30_pathology.csv',root/'data/RAPTOR_prostate_first30_pathology.csv',
                  root/'data/PROMIS/RAPTOR_prostate_first30_pathology.csv']
fast_pathology=next((path for path in pathology_tables if path.is_file()),pathology_tables[0])
pathology_directories=[promis_root/'Pathology_reports_matched',promis_root/'Pathology_reports',
                       root/'data/Pathology_reports_matched',root/'data/Pathology_reports']
default_pathology=next((path for path in pathology_directories if path.is_dir()),pathology_directories[0])
biopsy_templates=sorted(promis_root.glob('P-*/biopsy_template.csv')) if promis_root.is_dir() else []
if pf or fast_pathology.exists() or default_pathology.exists() or biopsy_templates:
    try:
        zones=(pathology_files(pf) if pf else read_csv(fast_pathology) if fast_pathology.exists()
               else pathology_files(sorted(default_pathology.glob('*.csv'))) if default_pathology.exists()
               else pathology_files(biopsy_templates))
        if rad is not None: zones=zones[zones.patient_id.astype(str).isin(set(rad.patientID.astype(str)))].copy()
    except Exception as e:st.error(str(e))
actions_ready=rad is not None and not zones.empty
if rad is None:
    st.error(f'Missing PROMIS radiology manifest. Expected RAPTOR_first100_manifest.csv under {promis_root} or {root/"data"}.')
if zones.empty:
    st.error(f'Missing PROMIS pathology. Expected RAPTOR_prostate_first30_pathology.csv or P-*/biopsy_template.csv under {promis_root}.')
dataset_key=(hashlib.sha256((rad.to_csv(index=False)+zones.to_csv(index=False)).encode()).hexdigest()
             if actions_ready else None)
st.subheader('Dataset summary')
if rad is not None:
    patient_count=rad.patientID.nunique()
    promis_counts=(rad.assign(_present=rad.existing_lesion_paths.astype(str).str.strip().ne(''))
                     .groupby('patientID')._present.sum().reindex(rad.patientID.unique(),fill_value=0))
    clara_median=(pd.to_numeric(rad.drop_duplicates('patientID').get('clara_lesion_count'),errors='coerce').median()
                  if 'clara_lesion_count' in rad else None)
    metric_patient,metric_clara,metric_promis=st.columns(3)
    metric_patient.metric('Patients',f'{patient_count}')
    metric_clara.metric('Median Clara lesions per patient','Unavailable' if pd.isna(clara_median) else f'{clara_median:g}')
    metric_promis.metric('Median PROMIS lesions per patient',f'{promis_counts.median():g}')
gg_panel,pirads_panel=st.columns(2)
with gg_panel:
    st.markdown('#### Gleason Grade Group distribution')
    gg_distribution=grade_group_distribution(zones)
    if gg_distribution.empty:
        st.info('no Gleason Grade available in this dataset')
    else:
        order=['Benign','GG1','GG2','GG3','GG4','GG5']
        figure=go.Figure(go.Bar(x=gg_distribution['Gleason Grade'],y=gg_distribution['Number'],
                               marker_color='#C2410C',text=gg_distribution['Number'],textposition='outside'))
        figure.update_xaxes(title='Gleason Grade',categoryorder='array',categoryarray=order)
        figure.update_yaxes(title='Number',rangemode='tozero')
        figure.update_layout(showlegend=False,margin=dict(l=20,r=20,t=15,b=20),height=330)
        st.plotly_chart(figure,use_container_width=True,config={'displayModeBar':False})
with pirads_panel:
    st.markdown('#### PI-RADS distribution')
    pirads_counts=pirads_distribution(rad)
    if pirads_counts.empty:
        st.info('no PI-RADS available in this dataset')
    else:
        figure=go.Figure(go.Bar(x=pirads_counts['PI-RADS'],y=pirads_counts['Number'],
                               marker_color='#2563EB',text=pirads_counts['Number'],textposition='outside'))
        figure.update_xaxes(title='PI-RADS',categoryorder='array',categoryarray=[1,2,3,4,5])
        figure.update_yaxes(title='Number',rangemode='tozero')
        figure.update_layout(showlegend=False,margin=dict(l=20,r=20,t=15,b=20),height=330)
        st.plotly_chart(figure,use_container_width=True,config={'displayModeBar':False})

st.subheader('Lesion-level cancer detection rate')
st.caption('All nonzero lesions are included. No positive pathology overlap is GG0; csPCa is GG≥2.')
@st.cache_data(show_spinner=False)
def compute_cdr(radiology,pathology,application_root,cache_version='cdr-v3-image-inventory'):
    return lesion_level_cdr(radiology,pathology,application_root)
if st.button('Calculate Clara and PROMIS CDR',type='primary',disabled=not actions_ready):
    try:
        with st.spinner('Assigning lesion pathology and calculating CDR…'):
            cdr_summary,cdr_lesions=compute_cdr(rad,zones,str(root),'cdr-v3-image-inventory')
            st.session_state['cdr_result']=(dataset_key,cdr_summary,cdr_lesions)
        st.success(f'CDR complete: {len(cdr_lesions)} lesions assigned.')
    except Exception as error:
        st.error(f'CDR could not complete: {error}')
cdr_saved=st.session_state.get('cdr_result')
if cdr_saved and cdr_saved[0]==dataset_key:
    _,cdr_summary,cdr_lesions=cdr_saved
    display_cdr=cdr_summary.copy()
    display_cdr['CDR (%)']=display_cdr.cdr_percent.round(1)
    st.dataframe(display_cdr[['source','endpoint','detected','total_lesions','CDR (%)']],
                 hide_index=True,use_container_width=True)
    st.download_button('Download lesion-level CDR assignments',cdr_lesions.to_csv(index=False),
                       'lesion_level_cdr.csv',mime='text/csv')
elif not actions_ready:
    st.info('Load the radiology datasheet and matched pathology reports to calculate CDR.')
st.subheader('Run radiology–pathology pipeline')
st.caption('Runs the matching cells ported from the supplied notebook. The notebook itself does not need to run.')

from fast_pipeline import run_pipeline
from pipeline import mri_root
@st.cache_data(show_spinner=False, ttl=3600)
def compute(rad, zones, inventory):
    return run_pipeline(rad,zones,root)
if actions_ready:
    key=dataset_key
    inventory = (str(mri_root(root)),)
    if st.button('Run matching pipeline',type='primary'):
        try:
            with st.spinner('Processing contours and biopsy zones…'):
                st.session_state['fusion_result']=(key,inventory,compute(rad,zones,inventory))
            st.success('Matching pipeline complete. Results are available below.')
        except Exception as e: st.error(f'Matching pipeline could not complete: {e}')
    saved=st.session_state.get('fusion_result')
    if saved and saved[:2]==(key,inventory):
        fusion=normalize_fusion(saved[2]); st.dataframe(fusion.astype(str))
        st.write('Spatial linkage status'); st.dataframe(fusion.link_status.value_counts(dropna=False))
        st.download_button('Export integrated results',fusion.to_csv(index=False),'integrated.csv')
else:
    st.info('Load the radiology datasheet and matched pathology reports to run matching.')
with st.expander('Optional previously computed fusion results'):
    f=st.file_uploader('Integrated lesion CSV',type='csv')
    if f is not None:
        try: fusion=normalize_fusion(read_csv(f))
        except Exception as e: st.error(str(e))
st.header('Interactive imaging')
viewer(fusion,zones,rad)
