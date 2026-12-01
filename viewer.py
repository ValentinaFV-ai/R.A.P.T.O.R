import io
import gzip
import numpy as np
import pandas as pd
import nibabel as nib
import plotly.graph_objects as go
import streamlit as st
from skimage.measure import find_contours
from nibabel.processing import resample_from_to

FIELDS=['lesion_id','mask_value','biopsy_id','cancer','gleason','report','verified']

def nifti(f):
    raw=f.getvalue()
    if f.name.endswith('.gz'): raw=gzip.decompress(raw)
    im=nib.as_closest_canonical(nib.Nifti1Image.from_bytes(raw))
    if len(im.shape)!=3: raise ValueError('Upload a 3D NIfTI volume, not a 4D series.')
    return im

def panel(pid, date, key, example=False):
    st.caption(f'{pid} | {date}' + (' — bundled example imaging' if example else ' — upload files for this exact examination'))
    with st.expander('How to upload images and link pathology', expanded=not example):
        st.markdown("""1. Select the MRI sequence and upload its 3D `.nii` or `.nii.gz` volume.
2. Upload an integer lesion mask (background 0, each lesion a distinct positive integer). Optionally upload the gland mask. Files must already share physical coordinates.
3. Download the pathology mapping template and fill one row per lesion mask value.
4. Review the mapping table and correct editable values. Confirm alignment and linkage only after checking source data.
5. Scroll through slices, hover over a contour or select its label below to read pathology. Export the edited mapping before leaving.

| Field | Entry |
|---|---|
| lesion_id | Stable lesion identifier, e.g. L1 |
| mask_value | Integer label in the mask, e.g. 1 |
| biopsy_id | Matched source biopsy identifier |
| cancer | 1 = any cancer; 0 = matched benign biopsy; blank = unknown |
| gleason | Original score, e.g. 3+4; blank if unavailable |
| report | Original de-identified pathology text |
| verified | true only after source linkage is checked; otherwise false |

Red = verified cancer; green = verified benign biopsy; amber = unknown/unverified. Affine resampling is not registration. Do not infer biopsy matching from patient ID alone. Mask values cannot be edited here; correct the source mapping file and re-upload if needed.""")
    seq=st.selectbox('Sequence',['T2-weighted','High-b DWI','ADC'],key=key+'seq')
    demo=False if example else st.checkbox('Illustrative synthetic volume',value=key.startswith('synthetic_preview_'),key=key+'demo')
    if example:
        from pathlib import Path
        root=Path(__file__).parent/'data/example_case'
        st.warning('DEMONSTRATION ONLY: actual imaging; invented pathology. Not a patient diagnosis or research reference standard.')
        try:
            im=nib.as_closest_canonical(nib.load(str(root/({'T2-weighted':'t2.nii.gz','High-b DWI':'dwi.nii.gz','ADC':'adc.nii.gz'}[seq]))))
            a=im.get_fdata(dtype=np.float32)
            choice=st.radio('Lesion contour',['Clara segmentation','Original PROMIS contour','Compare both'],key=key+'contour',horizontal=True)
            clara=resample_from_to(nib.load(str(root/'clara_lesion.nii.gz')),im,order=0).get_fdata()>0
            original=resample_from_to(nib.load(str(root/'lesion_a1.nii.gz')),im,order=0).get_fdata()>0
            mask=(original if choice=='Original PROMIS contour' else clara).astype(int)
            st.caption('Clara segmentation and original annotation are separate masks; correspondence to biopsy is hypothetical.')
            if not mask.any(): st.warning('Selected contour is not represented on this sequence grid. Try T2-weighted.')
            gland=resample_from_to(nib.load(str(root/'gland.nii.gz')),im,order=0).get_fdata()>0
            rows=pd.DataFrame([[('Original A1' if choice=='Original PROMIS contour' else 'Clara lesion'),1,'DEMO ONLY','1','3+4=7','SYNTHETIC: prostatic adenocarcinoma, ISUP Grade Group 2; any cancer positive; clinically significant cancer positive.',False]],columns=FIELDS)
        except Exception as e:
            st.error(f'Bundled MRI could not be loaded from data/example_case: {e}')
            return
    elif demo:
        x,y,z=np.mgrid[-1:1:96j,-1:1:96j,-1:1:24j]; rng=np.random.default_rng(7)
        gland=(x*x/.42**2+(y+.12)**2/.32**2+z*z/.8**2)<1
        a=35+30*np.exp(-(x*x+y*y))+45*gland+rng.normal(0,3,x.shape)
        mask=np.zeros(x.shape,int);mask[((x+.18)**2+(y+.12)**2+z*z*.12)<.11**2]=1
        a[mask==1]-=25
        if seq=='High-b DWI':a=130-a
        if seq=='ADC':a=a*12
        rows=pd.DataFrame([['L1',1,'SYN-B1','1','3+4','Synthetic biopsy: adenocarcinoma, Gleason 3+4.',True]],columns=FIELDS)
        st.warning('Synthetic schematic volume and pathology; not PROMIS or a diagnostic MRI.')
    else:
        f=st.file_uploader('MRI NIfTI (.nii or .nii.gz)',type=['nii','gz'],key=key+'im'+seq)
        m=st.file_uploader('Lesion label mask in same physical space',type=['nii','gz'],key=key+'mask')
        g=st.file_uploader('Optional prostate gland mask',type=['nii','gz'],key=key+'gland')
        p=st.file_uploader('Mapped lesion pathology CSV/XLSX',type=['csv','xlsx'],key=key+'path')
        st.download_button('Download pathology mapping template',pd.DataFrame(columns=FIELDS).to_csv(index=False),'lesion_mapping.csv',key=key+'template')
        if not f:return
        try:
            im=nifti(f);a=im.get_fdata(dtype=np.float32);mask=np.zeros(a.shape,int);gland=np.zeros(a.shape,bool)
            if m:mask=np.rint(resample_from_to(nifti(m),im,order=0).get_fdata()).astype(int)
            if g:gland=resample_from_to(nifti(g),im,order=0).get_fdata()>0
            rows=(pd.read_excel(p) if p.name.endswith('.xlsx') else pd.read_csv(p)) if p else pd.DataFrame(columns=FIELDS)
            if not set(FIELDS)<=set(rows):raise ValueError('Use the mapping template headers.')
            rows=rows.fillna('');rows['mask_value']=pd.to_numeric(rows.mask_value,errors='raise').astype(int)
            if rows.mask_value.duplicated().any():raise ValueError('One reviewed mapping row per mask label is required.')
            st.caption('Masks resampled by NIfTI affine, not registered. Confirm alignment visually and verify biopsy linkage.')
        except Exception as e:st.error(str(e));return
    rows=st.data_editor(rows,disabled=True if example else ['mask_value'],key=key+'edit'+str(demo)+str(date)+str(hash(rows.to_csv(index=False))),hide_index=True)
    confirmed=st.checkbox('I checked spatial alignment and pathology mapping',key=key+'confirm'+str(hash(rows.to_csv(index=False)))+str(hash(mask.tobytes()))) if not demo and not example else bool(demo)
    sl=st.slider('Axial slice',0,a.shape[2]-1,int(np.argmax(np.count_nonzero(mask,axis=(0,1)))) if example else a.shape[2]//2,key=key+'slice'+str(a.shape)+(choice if example else '')+seq);show=st.checkbox('Show contours',True,key=key+'show')
    img=a[:,:,sl].T; finite=img[np.isfinite(img)];lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
    fig=go.Figure(go.Heatmap(z=img,colorscale='Gray',zmin=lo,zmax=max(hi,lo+1e-6),showscale=False,hoverinfo='skip'))
    if show:
        for c in find_contours(gland[:,:,sl].T.astype(float),.5):fig.add_trace(go.Scatter(x=c[:,1],y=c[:,0],mode='lines',line=dict(color='#60a5fa',dash='dot'),hoverinfo='skip',showlegend=False))
        if example and choice=='Compare both':
            for c in find_contours(np.pad(original[:,:,sl].T.astype(float),1),.5):
                fig.add_trace(go.Scatter(x=c[:,1]-1,y=c[:,0]-1,mode='lines',line=dict(color='#c084fc',width=2,dash='dash'),name='Original PROMIS contour',hoverinfo='name',showlegend=True))
        for val in np.unique(mask[:,:,sl]):
            if val<=0:continue
            match=rows[rows.mask_value==val];r=match.iloc[0] if len(match)==1 else None
            verified=bool(confirmed and r is not None and str(r.verified).lower() in ('true','1','yes') and str(r.biopsy_id).strip())
            cancer=str(r.cancer).strip() if verified else ''; color={'1':'#fb7185','0':'#34d399'}.get(cancer,'#fbbf24')
            import html
            label=html.escape(str(r.lesion_id)) if r is not None else str(val)
            detail=('Biopsy '+html.escape(str(r.biopsy_id))+'<br>Gleason: '+html.escape(str(r.gleason))+'<br>'+html.escape(str(r.report))) if verified else 'Unverified or unmatched pathology'
            if example and r is not None:
                detail='SYNTHETIC PATHOLOGY — NOT VERIFIED<br>Gleason 3+4=7 · ISUP Grade Group 2<br>Hypothetical prostatic adenocarcinoma<br>Any cancer: positive · csPCa: positive'
            for c in find_contours(np.pad((mask[:,:,sl].T==val).astype(float),1),.5):
                fig.add_trace(go.Scatter(x=c[:,1]-1,y=c[:,0]-1,mode='lines',fill='toself',fillcolor='rgba(255,255,255,0.08)',line=dict(color=color,width=2),name='Lesion '+label,hoveron='fills+points',text=detail,hoverinfo='name+text',showlegend=example))
    fig.update_layout(template='plotly_dark',height=420,margin=dict(l=0,r=0,t=10,b=0),xaxis=dict(visible=False),yaxis=dict(visible=False,scaleanchor='x'),hovermode='closest')
    st.plotly_chart(fig,use_container_width=True,key=key+'plot');st.caption('Hover contour on desktop; tap on touch devices. Use the selector below if hover is unavailable.')
    labels=[int(v) for v in np.unique(mask) if v>0]
    if labels:
        val=st.selectbox('Lesion pathology',labels,key=key+'select');r=rows[rows.mask_value==val]
        if len(r):st.write(r.iloc[0].to_dict());st.caption('Source mapping: '+('reviewed' if confirmed and str(r.iloc[0].verified).lower() in ('true','1','yes') else 'unverified'))
        else:st.info('No matched pathology.')
    if not example:st.download_button('Export edited mapping',rows.to_csv(index=False),'reviewed_mapping.csv',key=key+'export')

def viewer(pid, dates, preview=False):
    st.subheader('Interactive radiology–pathology viewer')
    st.caption('PROMIS integration workspace • no automatic biopsy matching • research only')
    if preview:
        source=st.radio('Imaging source',['Bundled example patient MRI','Upload custom patient','Illustrative synthetic demonstration'],key='preview_source')
        if source=='Bundled example patient MRI':
            st.info('One actual MRI examination. No longitudinal follow-up supplied.')
            panel('P-10104751','Single examination (date unknown)','bundled_preview_',example=True)
            return
        if source=='Upload custom patient':
            panel('Custom patient','Uploaded examination','custom_preview_')
            return
        st.session_state.setdefault('synthetic_preview_demo',True)
        panel('Synthetic example','Illustrative examination','synthetic_preview_')
        return
    dates=list(dates);compare=st.checkbox('Compare two examinations',disabled=len(dates)<2,key='compare'+pid)
    if compare:
        a,b=st.columns(2)
        for i,col in enumerate((a,b)):
            with col:
                date=st.selectbox('Examination',dates,index=min(i,len(dates)-1),key=f'{pid}date{i}');panel(pid,date,f'{pid}{date}{i}')
    else:
        date=st.selectbox('Examination',dates,key=pid+'date');panel(pid,date,pid+date+'single')
