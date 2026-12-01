import streamlit as st
import pandas as pd
import plotly.express as px
import hashlib, json, io
from pathlib import Path
ROOT=Path(__file__).parent
st.set_page_config(page_title='RAPTOR',page_icon='🦖',layout='wide')
S=st.session_state
for k,v in {'records':None,'original':None,'approved':set(),'summaries':{},'summary_ok':set(),'released':False,'history':[],'version':0,'nav':'VerseGate','external_ok':False}.items():
    if k not in S:S[k]=v
if (ROOT/'assets/logo.png').exists():st.image(str(ROOT/'assets/logo.png'),width=850)
else:st.title('🦖 RAPTOR')
st.caption('Radiology And Pathology Tracking, Outcomes & Research | Research prototype · de-identified data only')
def read_file(f):
    return pd.read_excel(f) if f.name.lower().endswith('.xlsx') else pd.read_csv(f)
def load(df):
    required=['patient_id','exam_date','report_text']
    if not set(required)<=set(df.columns):raise ValueError('Required columns: '+', '.join(required))
    if df.empty:raise ValueError('Empty batch')
    df=df.copy().fillna('');df['patient_id']=df.patient_id.astype(str);df['exam_date']=pd.to_datetime(df.exam_date,errors='raise').dt.strftime('%Y-%m-%d')
    if (df.patient_id.str.strip()=='').any():raise ValueError('Missing patient ID')
    for c in ['modality','pathology','finding_id','measurement','unit','histopathology','indication','protocol','treatment','outcome']:
        if c not in df:df[c]=''
    df['measurement']=pd.to_numeric(df.measurement,errors='coerce');df['report_id']=[f'R{i+1:04}' for i in range(len(df))]
    S.records=df;S.original=df.copy(deep=True);S.approved=set();S.summaries={};S.summary_ok=set();S.released=False;S.history=[];S.version+=1

def summary(pid):
    d=S.records[S.records.patient_id==pid].sort_values('exam_date');lines=[]
    for _,r in d.iterrows():
        lines.append(f"{r.exam_date} | {r.modality} | {r.pathology} | {r.finding_id} | {r.measurement if pd.notna(r.measurement) else 'not recorded'} {r.unit} | Histopathology: {r.histopathology or 'not recorded'} | Source: {r.report_id}")
    return '\n'.join(lines)
def revoke(pid):
    S.summary_ok.discard(pid);S.summaries.pop(pid,None);S.released=False;S.version+=1

def source_view(pid=None):
    if S.original is None:return
    with st.expander('Original reports / source archive'):
        d=S.original if pid is None else S.original[S.original.patient_id==pid]
        q=st.text_input('Search patient, date, report ID or text',key=f'search_{S.nav}_{pid}')
        if q:d=d[d.astype(str).apply(lambda x:x.str.contains(q,case=False,regex=False)).any(axis=1)]
        if len(d):
            rid=st.selectbox('Original report',d.report_id,key=f'src_{S.nav}_{pid}');r=d[d.report_id==rid].iloc[0];st.write(r.exam_date,r.patient_id);st.text(r.report_text)
            if st.button('Edit extracted record',key=f'edit_{S.nav}_{pid}'):
                S.next_review=rid;S.nav='VerseGate';st.rerun()
        else:st.info('No matching source.')

def export(df,name):st.download_button('Download '+name,df.to_csv(index=False).encode(),name+'.csv','text/csv',key='dl_'+name)
navs=['VerseGate','PatientVerse','ResearchVerse','ModelVerse']
cols=st.columns(4)
for c,n in zip(cols,navs):
    if c.button(n,disabled=n in ['PatientVerse','ResearchVerse'] and not S.released,use_container_width=True):S.nav=n;st.rerun()
st.sidebar.write('Dataset version',S.version);st.sidebar.write('Clinical release:', 'Approved' if S.released else 'Pending')
S.hospital=st.sidebar.text_input('Institution',value=S.get('hospital','Demo hospital'))
S.template=st.sidebar.text_area('Institution report template',value=S.get('template','Findings:\nComparison:\nImpression:'))
if S.nav=='VerseGate':
    st.header('1 · Ingestion & human verification')
    f=st.file_uploader('Upload clinical batch (CSV or XLSX)',type=['csv','xlsx']);expected=st.number_input('Expected number of reports (0 = any)',0,100000,0)
    if st.button('Load synthetic 20-report demo'):load(pd.read_csv(ROOT/'data/clinical_demo.csv'));st.rerun()
    if f and st.button('Import batch'):
        try:
            d=read_file(f)
            if expected and len(d)!=expected:raise ValueError('Report count does not match expected count')
            load(d);st.rerun()
        except Exception as e:st.error(str(e))
    if S.records is not None:
        d=S.records;ids=list(d.report_id);pids=list(d.patient_id.unique());st.progress(len(S.approved)/len(d) if len(d) else 0);st.write(f'{len(S.approved)}/{len(d)} reports approved · {len(S.summary_ok)}/{len(pids)} summaries approved')
        st.dataframe(d.drop(columns=['report_text']),hide_index=True)
        pending=[x for x in ids if x not in S.approved]
        if 'next_review' in S:S.review_id=S.pop('next_review')
        if S.get('review_id') not in ids:S.review_id=pending[0] if pending else ids[0]
        rid=st.selectbox('Review report',ids,key='review_id');i=d.index[d.report_id==rid][0];r=d.loc[i]
        a,b=st.columns(2);a.subheader('Immutable source');a.text(S.original.loc[i,'report_text']);b.subheader('Editable extracted fields')
        with b.form('review_'+rid):
            edits={c:st.text_input(c,str(r[c]) if pd.notna(r[c]) else '') for c in ['exam_date','modality','pathology','finding_id','measurement','unit','histopathology','indication','protocol','treatment','outcome']}
            save=st.form_submit_button('Save correction');approve=st.form_submit_button('Approve & next report')
        if save or approve:
            try:
                edits['exam_date']=pd.to_datetime(edits['exam_date']).strftime('%Y-%m-%d');edits['measurement']=float(edits['measurement']) if edits['measurement'].strip() else float('nan')
                changes={c:{'before':str(r[c]),'after':str(v)} for c,v in edits.items() if str(r[c])!=str(v)}
                if changes:
                    S.history.append({'report_id':rid,'changes':changes});S.approved.discard(rid);revoke(r.patient_id)
                    for c,v in edits.items():S.records.at[i,c]=v
                if approve:S.approved.add(rid)
                # Widget state is updated before the next run via a separate callback flag.
                S.next_review=next((x for x in ids if x not in S.approved),rid) if approve else rid
                st.rerun()
            except Exception as e:st.error(str(e))
        if len(S.approved)==len(d) and len(d):
            st.subheader('2 · Verify patient summaries')
            pid=st.selectbox('Patient summary',pids);text=st.text_area('Editable longitudinal summary',S.summaries.get(pid,summary(pid)),key=f'sum_{pid}_{S.version}',height=180)
            if st.button('Approve patient summary'):
                S.summaries[pid]=text;S.summary_ok.add(pid);S.released=False;st.rerun()
            reviewer=st.text_input('Reviewer name');attest=st.checkbox('I authorize the reviewed dataset for research use',key=f'attest_{S.version}')
            if st.button('Authorize & unlock workspaces',disabled=not(reviewer.strip() and attest and len(S.summary_ok)==len(pids))):S.released=True;S.nav='PatientVerse';st.rerun()
        source_view();st.write('Correction history');st.json(S.history)
elif S.nav=='PatientVerse' and S.released:
    st.header('Individual patient · Radiology + pathology');pid=st.selectbox('Patient',S.records.patient_id.unique());d=S.records[S.records.patient_id==pid].sort_values('exam_date');st.text(S.summaries[pid]);st.dataframe(d.drop(columns=['report_text']),hide_index=True)
    for (finding,unit),g in d.dropna(subset=['measurement']).groupby(['finding_id','unit']):
        st.plotly_chart(px.line(g,x='exam_date',y='measurement',markers=True,title=f'{finding} ({unit})'),use_container_width=True)
    st.subheader('Histopathology & treatment');st.dataframe(d[['exam_date','histopathology','treatment','outcome']]);source_view(pid);export(d,'patient_'+pid)
    st.subheader('Institutional report draft');st.text_area('Draft — manually adapt to template',S.template+'\n\n'+S.summaries[pid],height=220)
elif S.nav=='ResearchVerse' and S.released:
    st.header('Cohort research');d=S.records.copy();p=st.multiselect('Pathology',d.pathology.unique(),default=list(d.pathology.unique()));d=d[d.pathology.isin(p)];st.metric('Unique patients',d.patient_id.nunique());st.metric('Reports',len(d));st.dataframe(d.drop(columns=['report_text']))
    for unit,g in d.dropna(subset=['measurement']).groupby('unit'):
        st.plotly_chart(px.line(g.sort_values('exam_date'),x='exam_date',y='measurement',color='patient_id',line_group='finding_id',markers=True,title=f'Measurements ({unit})'))
    source_view();export(d,'verified_cohort')
elif S.nav=='ModelVerse':
    st.header('Model evaluation · independent institutional import');st.caption('Existing outputs can be evaluated without releasing the clinical cohort.')
    source=st.radio('Dataset source',['External CSV/XLSX','Verified clinical cohort'],horizontal=True)
    if source=='Verified clinical cohort':
        if S.released:export(S.records,'benchmark_inputs');st.info('Export inputs, add independent reference and model outputs, then import under External CSV/XLSX.')
        else:st.warning('Clinical cohort not yet authorized.')
    else:
        f=st.file_uploader('Benchmark spreadsheet',type=['csv','xlsx'],key='benchmark');demo=st.checkbox('Use synthetic benchmark')
        if f or demo:
            try:
                d=read_file(f) if f else pd.read_csv(ROOT/'data/benchmark_demo.csv');st.dataframe(d);cs=list(d.columns)
                def pick(label,default):return st.selectbox(label,cs,index=cs.index(default) if default in cs else 0)
                ref=pick('Reference column','reference');pred=pick('Prediction column','prediction');group=st.selectbox('Condition / perturbation level',['None']+cs,index=cs.index('condition')+1 if 'condition' in cs else 0)
                metric=st.radio('Metric',['Exact match (normalized text)','Numeric absolute error']);reviewer=st.text_input('Benchmark reviewer');ok=st.checkbox('I verified the reference standard and column mapping')
                if st.button('Evaluate imported predictions',disabled=not(ok and reviewer.strip() and ref!=pred)):
                    out=d.copy();valid=d[ref].notna()&d[pred].notna()
                    if metric.startswith('Exact'):out['score']=(d[ref].astype(str).str.strip().str.casefold()==d[pred].astype(str).str.strip().str.casefold()).astype(float).where(valid)
                    else:out['score']=(pd.to_numeric(d[ref],errors='coerce')-pd.to_numeric(d[pred],errors='coerce')).abs().where(valid)
                    S.eval_out=out;S.eval_metric=metric;S.eval_group=group;S.eval_sig=hashlib.sha256(d.to_csv(index=False).encode()+str((ref,pred,group,metric,reviewer)).encode()).hexdigest()
                sig=hashlib.sha256(d.to_csv(index=False).encode()+str((ref,pred,group,metric,reviewer)).encode()).hexdigest()
                if ok and S.get('eval_sig')==sig:
                    out=S.eval_out;st.metric('Exact match rate' if metric.startswith('Exact') else 'Mean absolute error',f'{out.score.mean():.3f}');st.write('Scored rows',int(out.score.count()),'of',len(out));st.dataframe(out)
                    if group!='None':
                        agg=out.groupby(group,dropna=False).score.agg(['mean','count']).reset_index();st.plotly_chart(px.bar(agg,x=group,y='mean',hover_data=['count'],title='Performance by imported condition'));st.dataframe(agg)
                    export(out,'benchmark_results')
            except Exception as e:st.error(str(e))
    source_view()
    st.info('Robustness testing requires predictions generated on perturbed inputs. This MVP compares imported conditions; it does not call live LLMs or infer semantic correctness.')
