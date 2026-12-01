import pandas as pd
import streamlit as st
import plotly.express as px

def binary_metrics(d):
    r=pd.to_numeric(d.reference,errors='coerce');p=pd.to_numeric(d.prediction,errors='coerce');valid=r.isin([0,1])&p.isin([0,1]);r=r[valid];p=p[valid]
    tp=int(((r==1)&(p==1)).sum());tn=int(((r==0)&(p==0)).sum());fp=int(((r==0)&(p==1)).sum());fn=int(((r==1)&(p==0)).sum())
    div=lambda a,b:a/b if b else float('nan')
    return dict(n=len(r),excluded=len(d)-len(r),TP=tp,TN=tn,FP=fp,FN=fn,sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),accuracy=div(tp+tn,len(r)),PPV=div(tp,tp+fp),NPV=div(tn,tn+fn))

def benchmark():
    st.subheader('Binary lesion classification & external human reference')
    endpoint=st.radio('Outcome definition',['Any cancer','Clinically significant cancer (GG ≥2)'],key='binary_endpoint')
    with st.expander('How to enter predictions and published benchmarks', expanded=True):
        st.markdown("""**AI predictions:** download the prediction template. Enter one row per globally unique lesion ID and condition. `reference` is the verified pathology label; `prediction` is the model label. Use 0 or 1 for both, and leave unknown labels blank (excluded). `condition` identifies clean or perturbed input, e.g. clean or missing_context. Use the same lesion IDs and endpoint across conditions.

**Endpoint:** Any cancer includes Gleason 3+3 and higher; clinically significant cancer uses Grade Group 2 or higher. Prepare labels for the selected endpoint before uploading. Changing the selector does not recode your file.

**Human reference:** download the benchmark template and enter one row per published study/institution/threshold. Enter study, institution, endpoint (exact selector wording), unit (`lesion classification` only if applicable), threshold (e.g. PI-RADS >=4), reference_standard (e.g. targeted biopsy), n (denominator), citation (DOI or URL), and sensitivity, specificity, accuracy, PPV, NPV as fractions from 0 to 1. Leave unreported values blank. Do not mix patient-level and lesion-level metrics or detection and classification.

Upload both CSVs, inspect the tables and confirm the binary labels and matching. Results are descriptive external comparisons, not evidence of superiority. Export the results before closing.""")
    st.caption('Existing contours only; this is not independent lesion detection. Unknown reference labels are excluded.')
    st.markdown('[Selected multicenter study (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11899360/) — team must verify endpoint, threshold and published metrics.')
    fields=['study','institution','endpoint','unit','threshold','reference_standard','sensitivity','specificity','accuracy','PPV','NPV','n','citation']
    st.download_button('Human benchmark template',pd.DataFrame(columns=fields).to_csv(index=False),'human_reference.csv')
    h=st.file_uploader('Published human benchmark CSV',type=['csv'],key='human_ref');f=st.file_uploader('AI predictions CSV: lesion_id, reference, prediction, condition',type=['csv'],key='binary_pred')
    st.download_button('Prediction template',pd.DataFrame(columns=['lesion_id','reference','prediction','condition']).to_csv(index=False),'binary_predictions.csv')
    if h:
        human=pd.read_csv(h);st.dataframe(human)
    else:human=None
    if f:
        d=pd.read_csv(f);st.dataframe(d)
        if not {'lesion_id','reference','prediction'}<=set(d):st.error('Missing required columns');return
        if 'condition' not in d:d['condition']='clean'
        if d.duplicated(['lesion_id','condition']).any():st.error('Duplicate lesion IDs within condition');return
        if st.checkbox('I verified binary labels, lesion matching and endpoint',key='binary_ok'+str(hash(f.getvalue()))+endpoint):
            out=pd.DataFrame([dict(condition=k,**binary_metrics(g)) for k,g in d.groupby('condition',dropna=False)]);st.dataframe(out);st.plotly_chart(px.bar(out,x='condition',y=['sensitivity','specificity','accuracy'],barmode='group'))
            st.download_button('Export binary results',out.to_csv(index=False),'binary_results.csv')
            if human is not None and set(fields)<=set(human):
                matched=human[(human.endpoint==endpoint)&(human.unit=='lesion classification')]
                st.write('Endpoint/unit matched external references (context only)');st.dataframe(matched)
                st.caption('No superiority inference: verify threshold, reference standard and case mix separately.')
