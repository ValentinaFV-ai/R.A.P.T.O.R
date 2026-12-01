from pathlib import Path
import pandas as pd
import streamlit as st
from viewer import viewer
from benchmarks import metrics
st.set_page_config(page_title='RAPTOR',layout='wide')
root=Path(__file__).parent
if (root/'assets/logo.png').exists():st.image(str(root/'assets/logo.png'),width=180)
st.title('RAPTOR | AI model validation')
st.caption('Research prototype · Radiology–pathology correlation · No clinical decision use')
keys=['patient_id','lesion_id']
def upload(label,fields,key):
    st.download_button('Download '+label+' template',pd.DataFrame(columns=fields).to_csv(index=False),key+'.csv',key=key+'template')
    f=st.file_uploader(label,type=['csv'],key=key)
    if f is None:return None
    try:
        d=pd.read_csv(f,dtype=str,keep_default_na=False);d.columns=d.columns.str.strip()
        with st.expander('Map CSV columns — '+label):
            mapping={}
            for field in fields:
                opts=['Not provided']+list(d.columns);mapping[field]=st.selectbox(field,opts,index=opts.index(field) if field in opts else 0,key=key+field)
        out=pd.DataFrame({k:d[v].str.strip() for k,v in mapping.items() if v!='Not provided'})
        if not set(keys)<=set(out):raise ValueError('Map patient_id and lesion_id.')
        if (out[keys]=='').any().any():raise ValueError('Patient and lesion identifiers cannot be blank.')
        return out
    except Exception as e:st.error(str(e));return None
st.header('1. Upload notebook outputs')
st.info('Export CSVs from Jupyter or Colab. Use matching patient and lesion IDs. Map column names if different. No manual approval is required.')
rad=upload('Radiology reports (required)',keys+['report','prediction','condition','endpoint'],'radiology')
path=upload('Pathology reports (required)',keys+['report','gleason','reference','source','endpoint'],'pathology')
local=upload('In-house dataset (optional)',keys+['prediction','reference','condition','endpoint','source'],'institution')
st.header('2. Interactive imaging')
viewer(path)
st.header('3. AI model validation')
endpoint=st.radio('Cancer endpoint',['any_cancer','csPCa_GG2plus'])
st.caption('Use 0 or 1 for binary labels. Any cancer includes Grade Group 1; csPCa uses Grade Group ≥2. Existing lesion classification is not lesion detection.')
def evaluate(d,label):
    if not {'prediction','reference','source','endpoint'}<=set(d):st.info(label+': map binary prediction, reference, source and endpoint columns to calculate metrics.');return
    d=d[d.endpoint==endpoint].copy();d['condition']=d.get('condition','clean');d['condition']=d.condition.replace('','clean')
    if d.duplicated(keys+['condition']).any():st.error(label+': duplicate lesion/condition records.');return
    if d.empty:st.info(label+': no records for selected endpoint.');return
    for source,g in d.groupby('source',dropna=False):
        st.write(label+' — '+(source or 'unspecified source'))
        if source!='histopathology_reference':st.warning('Agreement only: source is not declared original histopathological reference.')
        out=pd.DataFrame([dict(condition=c,**metrics(x)) for c,x in g.groupby('condition')]);st.dataframe(out);st.download_button('Export '+label+' '+str(source),out.to_csv(index=False),label.replace(' ','_')+'.csv',key=label+str(source))
        if len(out)>1:st.caption('Condition metrics are descriptive; compare identical lesion sets before interpreting degradation.')
if rad is not None and path is not None:
    if path.duplicated(keys).any():st.error('Pathology CSV must have one row per patient and lesion.')
    else:
        r=rad.rename(columns={'report':'radiology_report','endpoint':'rad_endpoint'});p=path.rename(columns={'report':'pathology_report'});d=r.merge(p,on=keys,how='left',indicator=True);st.write(f'Matched rows: {(d._merge=="both").sum()} / {len(d)}');st.dataframe(d)
        if 'rad_endpoint' in d and 'endpoint' in d:
            mismatch=d.rad_endpoint!=d.endpoint;st.caption(f'Excluded unmatched or endpoint-mismatched rows: {mismatch.sum()}');evaluate(d[~mismatch],'Notebook outputs')
        else:st.info('Map endpoint in both CSVs to enable evaluation.')
else:st.info('Upload both required report CSVs to calculate results. The example MRI is available independently.')
if local is not None:evaluate(local,'In-house dataset')
with st.expander('Published multicenter radiologist benchmark'):
    st.markdown('[Selected study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11899360/) — enter verified published values; no default numerical claims.')
    st.caption('Enter fractions 0–1, endpoint, unit, threshold, reference standard and citation. External comparison is contextual, not head-to-head.')
    fields=['study','endpoint','unit','threshold','reference_standard','sensitivity','specificity','accuracy','PPV','NPV','citation'];st.download_button('Benchmark template',pd.DataFrame(columns=fields).to_csv(index=False),'human_benchmark.csv');f=st.file_uploader('Optional published benchmark CSV',type=['csv'])
    if f:
        try:
            h=pd.read_csv(f);st.dataframe(h);st.caption('Confirm comparable endpoint, classification unit and reference standard before interpretation.')
        except Exception as e:st.error(str(e))
