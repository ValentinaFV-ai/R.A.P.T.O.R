import streamlit as st
import pandas as pd
import plotly.express as px
import hashlib, json, io
from viewer import viewer, panel
from benchmarks import benchmark
from pathlib import Path
ROOT=Path(__file__).parent
st.set_page_config(page_title='RAPTOR',page_icon='🦖',layout='wide')
S=st.session_state
for k,v in {'records':None,'original':None,'approved':set(),'summaries':{},'summary_ok':set(),'released':False,'history':[],'version':0,'nav':'Data Upload & Verification','external_ok':False}.items():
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
    S.records=df;S.original=df.copy(deep=True);S.approved=set();S.summaries={};S.summary_ok=set();S.released=False;S.history=[];S.version+=1;S.pop('next_summary',None);S.pop('summary_patient',None)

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
                S.next_review=rid;S.nav='Data Upload & Verification';st.rerun()
        else:st.info('No matching source.')

def export(df,name):st.download_button('Download '+name,df.to_csv(index=False).encode(),name+'.csv','text/csv',key='dl_'+name)
navs=['Data Upload & Verification','Individual Patient Tracking','Cohort Analysis','AI Evaluation & Benchmarking']
cols=st.columns(4)
for c,n in zip(cols,navs):
    if c.button(n,disabled=n in ['Individual Patient Tracking','Cohort Analysis'] and not S.released,use_container_width=True):S.nav=n;st.rerun()
st.sidebar.write('Dataset version',S.version);st.sidebar.write('Clinical release:', 'Approved' if S.released else 'Pending')
st.sidebar.caption('Optional: enter your institution and report headings. These are used as a manual draft scaffold, not automatic extraction rules.')
S.hospital=st.sidebar.text_input('Institution',value=S.get('hospital','Demo hospital'))
S.template=st.sidebar.text_area('Institution report template',value=S.get('template','Findings:\nComparison:\nImpression:'))
if S.nav=='Data Upload & Verification':
    st.header('1 · Data Upload & Verification')
    st.info('Start here: download the template, enter your data, upload it, review each report, approve patient summaries, then authorize the dataset.')
    with st.expander('What should I enter? Required fields and examples', expanded=True):
        st.markdown("""Use one row per report with one tracked finding. Keep the column names unchanged. CSV or XLSX accepted.

| Column | What to enter | Example |
|---|---|---|
| patient_id (required) | De-identified stable patient ID | P001 |
| exam_date (required) | Actual exam date, YYYY-MM-DD | 2025-01-15 |
| report_text (required) | Original de-identified source text | MRI shows a right peripheral lesion |
| modality | Imaging modality | MRI |
| pathology | Disease or finding category | Prostate cancer |
| finding_id | Stable ID for the same finding across exams | L1 |
| measurement / unit | Numeric size and its unit | 12 / mm |
| histopathology | Matched biopsy findings, with date if available | Gleason 3+4 |
| indication / protocol | Reason and technique | Elevated PSA / mpMRI |
| treatment / outcome | Documented therapy and outcome | Surveillance / stable |

Leave unknown optional values blank; never invent dates, measurements or pathology. Structured values must be entered by your team; automatic AI extraction is not implemented. Importing a new batch replaces the current session dataset.""")
    st.markdown('[PROMIS-curated source](https://github.com/pipiwang/PROMIS-curated) · team maps original columns to RAPTOR schema before import.')
    st.download_button('Clinical import template',pd.DataFrame(columns=['patient_id','exam_date','report_text','modality','pathology','finding_id','measurement','unit','histopathology','indication','protocol','treatment','outcome']).to_csv(index=False),'clinical_template.csv')
    if st.button('Load Example Case — prostate MRI',use_container_width=True):S.nav='Example case';st.rerun()
    if st.button('Preview imaging viewer without importing clinical data'):S.nav='Imaging preview';st.rerun()
    f=st.file_uploader('Upload clinical batch (CSV or XLSX)',type=['csv','xlsx']);expected=st.number_input('Expected number of reports (0 = any)',0,100000,0)
    if st.button('Load synthetic prostate cancer demo (20 reports)'):
        try:load(pd.read_csv(ROOT/'data/clinical_demo.csv'));st.rerun()
        except FileNotFoundError:st.error('Upload data/clinical_demo.csv to the repository.')
    if f and st.button('Import batch'):
        try:
            d=read_file(f)
            if expected and len(d)!=expected:raise ValueError('Report count does not match expected count')
            load(d);st.rerun()
        except Exception as e:st.error(str(e))
    if S.records is not None:
        d=S.records;ids=list(d.report_id);pids=list(d.patient_id.unique());st.progress(len(S.approved)/len(d),text=f'Reports approved: {len(S.approved)} of {len(d)}');st.progress(len(S.summary_ok)/len(pids),text=f'Patient summaries approved: {len(S.summary_ok)} of {len(pids)}')
        st.dataframe(d.drop(columns=['report_text']),hide_index=True)
        pending=[x for x in ids if x not in S.approved]
        if 'next_review' in S:S.review_id=S.pop('next_review')
        if S.get('review_id') not in ids:S.review_id=pending[0] if pending else ids[0]
        rid=st.selectbox('Review report',ids,key='review_id');i=d.index[d.report_id==rid][0];r=d.loc[i]
        a,b=st.columns(2);a.subheader('Immutable source');a.text(S.original.loc[i,'report_text']);b.subheader('Editable extracted fields');b.caption('Compare every field against the original report. Save correction keeps the record pending; Approve & next confirms the reviewed record. Changes revoke affected summary approval and release.')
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
            st.subheader('2 · Verify patient summaries');st.info('Select each patient, correct the generated timeline against source reports, then approve it. After all summaries are approved, enter your reviewer name, check the authorization box and unlock the research workspaces.')
            pending_summaries=[x for x in pids if x not in S.summary_ok]
            st.progress(len(S.summary_ok)/len(pids),text=f'Patient summaries approved: {len(S.summary_ok)} of {len(pids)}')
            st.dataframe(pd.DataFrame({'Patient':pids,'Status':['Approved' if x in S.summary_ok else 'Pending review' for x in pids]}),hide_index=True)
            if 'next_summary' in S:S.summary_patient=S.pop('next_summary')
            if S.get('summary_patient') not in pids:S.summary_patient=pending_summaries[0] if pending_summaries else pids[0]
            pid=st.selectbox('Patient summary',pids,key='summary_patient',format_func=lambda x: ('Approved - ' if x in S.summary_ok else 'Pending - ')+x)
            text=st.text_area('Editable longitudinal summary',S.summaries.get(pid,summary(pid)),key=f'sum_{pid}_{S.version}',height=180)
            if pid in S.summary_ok and text!=S.summaries.get(pid):
                S.summary_ok.discard(pid);S.released=False;st.rerun()
            if st.button('Approve & go to next patient',disabled=not text.strip()):
                S.summaries[pid]=text;S.summary_ok.add(pid);S.released=False
                S.next_summary=next((x for x in pids if x not in S.summary_ok),pid);st.rerun()
            reviewer=st.text_input('Reviewer name');attest=st.checkbox('I authorize the reviewed dataset for research use',key=f'attest_{S.version}')
            missing=[]
            if pending_summaries:missing.append(f'{len(pending_summaries)} patient summaries still pending')
            if not reviewer.strip():missing.append('Enter reviewer name')
            if not attest:missing.append('Check the authorization box')
            if missing:st.warning('Before unlocking: '+'; '.join(missing))
            else:st.success('All reports and patient summaries approved. Ready to unlock.')
            if st.button('Authorize & unlock workspaces',disabled=bool(missing)):S.released=True;S.nav='Individual Patient Tracking';st.rerun()
        source_view();st.write('Correction history');st.json(S.history)
elif S.nav=='Imaging preview':
    st.warning('Independent viewer preview; not released clinical data.')
    viewer('PREVIEW',['Illustrative baseline','Illustrative follow-up'], preview=True)
elif S.nav=='Example case':
    st.header('Example case — Interactive radiology–pathology viewer')
    st.info('One actual imaging examination; date unknown. No longitudinal follow-up supplied. Synthetic pathology is isolated from clinical and AI evaluation datasets.')
    viewer('PREVIEW',['Illustrative baseline','Illustrative follow-up'], preview=True)
elif S.nav=='Individual Patient Tracking' and S.released:
    st.header('Individual Patient Tracking');st.info('Select a patient to view the approved timeline. Use the imaging viewer to upload the MRI and matching masks for the selected exam. Edit clinical records through the original reports archive; corrections require renewed approval.');pid=st.selectbox('Patient',S.records.patient_id.unique());d=S.records[S.records.patient_id==pid].sort_values('exam_date');st.text(S.summaries[pid]);st.dataframe(d.drop(columns=['report_text']),hide_index=True)
    for (finding,unit),g in d.dropna(subset=['measurement']).groupby(['finding_id','unit']):
        st.plotly_chart(px.line(g,x='exam_date',y='measurement',markers=True,title=f'{finding} ({unit})'),use_container_width=True)
    viewer(pid,d.exam_date.unique());st.subheader('Histopathology & treatment');st.dataframe(d[['exam_date','histopathology','treatment','outcome']]);source_view(pid);export(d,'patient_'+pid)
    st.subheader('Institutional report draft');st.text_area('Draft — manually adapt to template',S.template+'\n\n'+S.summaries[pid],height=220)
elif S.nav=='Cohort Analysis' and S.released:
    st.header('Cohort Analysis');st.info('Select disease categories to filter the verified cohort. Counts distinguish patients from reports. Compare measurements only within consistent units and finding IDs; export the filtered records for further analysis.');d=S.records.copy();p=st.multiselect('Pathology',d.pathology.unique(),default=list(d.pathology.unique()));d=d[d.pathology.isin(p)];st.metric('Unique patients',d.patient_id.nunique());st.metric('Reports',len(d));st.dataframe(d.drop(columns=['report_text']))
    for unit,g in d.dropna(subset=['measurement']).groupby('unit'):
        st.plotly_chart(px.line(g.sort_values('exam_date'),x='exam_date',y='measurement',color='patient_id',line_group='finding_id',markers=True,title=f'Measurements ({unit})'))
    source_view();export(d,'verified_cohort')
elif S.nav=='AI Evaluation & Benchmarking':
    st.header('AI Evaluation & Benchmarking');st.info('Choose binary lesion classification below, or use the general spreadsheet evaluation further down for report extraction or numeric measurements. No live AI inference is performed.');benchmark();st.divider();st.caption('Existing outputs can be evaluated without releasing the clinical cohort.')
    st.markdown('**General spreadsheet evaluation:** upload reference answers and model outputs in separate columns. Select the corresponding columns, choose exact text match or numeric absolute error, and optionally group by condition. Enter a reviewer and confirm the mapping before evaluating.');source=st.radio('Dataset source',['External CSV/XLSX','Verified clinical cohort'],horizontal=True)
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
