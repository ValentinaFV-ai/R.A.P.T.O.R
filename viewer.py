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


def local_stack(a,layers,initial):
    import base64,json
    from PIL import Image
    from scipy.ndimage import binary_erosion
    import streamlit.components.v1 as components
    finite=a[np.isfinite(a)];lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
    def png(arr):
        b=io.BytesIO();Image.fromarray(arr).save(b,format='PNG');return base64.b64encode(b.getvalue()).decode('ascii')
    frames=[]
    for k in range(a.shape[2]):
        gray=np.nan_to_num(np.clip((a[:,:,k].T-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)[::-1]
        rgb=np.repeat(gray[:,:,None],3,axis=2).astype(float)
        hit=np.zeros((*gray.shape,3),np.uint8)
        for i,(vol,name,color,detail) in enumerate(layers):
            b=vol[:,:,k].T[::-1].astype(bool)
            rgb[b]=rgb[b]*.6+np.array(color)*.4
            rgb[b & ~binary_erosion(b)]=color
            if i<24:hit[:,:,i//8] |= b.astype(np.uint8)*(1<<(i%8))
        frames.append([png(rgb.astype(np.uint8)),png(hit)])
    payload=json.dumps({'frames':frames,'initial':int(initial),'layers':[[n,d,list(c)] for _,n,c,d in layers]}).replace('<','\\u003c')
    components.html("""<style>body{margin:0;font:14px system-ui;color:#667085}canvas{display:block;width:100%;height:390px;object-fit:contain;background:#111;touch-action:none}input{width:100%;accent-color:#28865c}#info{min-height:55px;padding:8px;white-space:pre-wrap}#legend{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0}</style><div id="legend"></div><div id="status">Preloading MRI stack…</div><input id="slider" type="range" disabled><canvas id="view" tabindex="0"></canvas><div id="info">Hover or tap a mask for pathology. Scroll or drag vertically to navigate.</div><script>const data="""+payload+""";const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),slider=document.getElementById('slider'),status=document.getElementById('status'),info=document.getElementById('info'),legend=document.getElementById('legend');const hit=document.createElement('canvas'),hc=hit.getContext('2d',{willReadFrequently:true});let index=data.initial,ready=false;for(const [n,d,c] of data.layers){let el=document.createElement('span');el.textContent='■ '+n;el.style.color='rgb('+c.join(',')+')';legend.append(el)}function load(s){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/png;base64,'+s})}let frames;function draw(n){if(!ready)return;index=Math.max(0,Math.min(frames.length-1,n));let [im,hm]=frames[index];if(canvas.width!==im.width||canvas.height!==im.height){canvas.width=hit.width=im.width;canvas.height=hit.height=im.height}ctx.drawImage(im,0,0);hc.drawImage(hm,0,0);slider.value=index;status.textContent='Axial slice '+(index+1)+' / '+frames.length;info.textContent='Hover or tap a mask for pathology.'}Promise.all(data.frames.map(f=>Promise.all(f.map(load)))).then(f=>{frames=f;ready=true;slider.max=f.length-1;slider.min=0;slider.disabled=false;draw(index)}).catch(()=>status.textContent='MRI preload failed.');slider.oninput=()=>draw(+slider.value);canvas.addEventListener('wheel',e=>{e.preventDefault();draw(index+Math.sign(e.deltaY))},{passive:false});canvas.onkeydown=e=>{if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();draw(index+(e.key==='ArrowUp'?1:-1))}};function inspect(e){if(!ready)return;let r=canvas.getBoundingClientRect(),scale=Math.min(r.width/canvas.width,r.height/canvas.height),x=Math.floor((e.clientX-r.left-(r.width-canvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-canvas.height*scale)/2)/scale);if(x<0||y<0||x>=canvas.width||y>=canvas.height)return;let p=hc.getImageData(x,y,1,1).data;let found=data.layers.filter((_,i)=>i<24&&(p[Math.floor(i/8)]&(1<<(i%8))));info.textContent=found.map(l=>l[0]+': '+l[1]).join(' | ')||'No segmentation at this pixel.'}let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={y:e.clientY,i:index};inspect(e)};canvas.onpointermove=e=>{if(drag&&e.pointerType!=='mouse'){draw(drag.i+Math.trunc((drag.y-e.clientY)/12))}else inspect(e)};canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointercancel=()=>drag=null;</script>""",height=540,scrolling=False)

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

Colors distinguish segmentation sources, not diagnoses. Affine resampling is not registration. Do not infer biopsy matching from patient ID alone. Mask values cannot be edited here; correct the source mapping file and re-upload if needed.""")
    seq=st.selectbox('Sequence',['T2-weighted','High-b DWI','ADC'],key=key+'seq')
    demo=False if example else st.checkbox('Illustrative synthetic volume',value=key.startswith('synthetic_preview_'),key=key+'demo')
    if example:
        from pathlib import Path
        root=Path(__file__).parent/'data/example_case'
        st.warning('DEMONSTRATION ONLY: actual imaging; invented pathology. Not a patient diagnosis or research reference standard.')
        try:
            im=nib.as_closest_canonical(nib.load(str(root/({'T2-weighted':'t2.nii.gz','High-b DWI':'dwi.nii.gz','ADC':'adc.nii.gz'}[seq]))))
            a=im.get_fdata(dtype=np.float32)
            choice='Compare both'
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
    import html
    layers=[]
    show=st.checkbox('Show segmentation masks',True,key=key+'show')
    if show:
        if st.checkbox('Prostate gland (blue)',True,key=key+'showgland'):
            layers.append((gland,'Prostate gland',(0,100,255),'Anatomical gland mask'))
        if example:
            detail='Hypothetical pathology — not verified. Gleason 3+4=7; ISUP Grade Group 2. Biopsy correspondence not established.'
            if st.checkbox('Original PROMIS lesion (red)',True,key=key+'showoriginal'):
                layers.append((original,'Original PROMIS lesion',(255,0,0),detail))
            if st.checkbox('Clara segmentation (yellow)',True,key=key+'showclara'):
                layers.append((clara,'Clara segmentation',(255,255,0),detail))
        else:
            for val in np.unique(mask):
                if val<=0:continue
                match=rows[rows.mask_value==val];r=match.iloc[0] if len(match)==1 else None
                verified=bool(confirmed and r is not None and str(r.verified).lower() in ('true','1','yes') and str(r.biopsy_id).strip())
                label='Lesion '+(str(r.lesion_id) if r is not None else str(val))
                detail=('Biopsy '+str(r.biopsy_id)+' | Gleason: '+str(r.gleason)+' | '+str(r.report)) if verified else 'Unverified or unmatched pathology'
                if demo:detail='SYNTHETIC: '+detail
                if st.checkbox(label,True,key=key+'showlesion'+str(val)):
                    layers.append((mask==val,label,[(255,0,0),(0,200,0),(255,255,0)][(int(val)-1)%3],detail))
    local_stack(a,layers,int(np.argmax(np.count_nonzero(mask,axis=(0,1)))) if example else a.shape[2]//2)
    labels=[int(v) for v in np.unique(mask) if v>0]
    if example:
        selected=st.selectbox('Lesion pathology',['Clara segmentation','Original PROMIS lesion'],key=key+'examplepath')
        st.warning('Hypothetical pathology for demonstration only; biopsy correspondence is not established.')
        st.markdown('**'+selected+'** — Illustrative adenocarcinoma, Gleason 3+4=7, ISUP Grade Group 2.')
    elif labels:
        val=st.selectbox('Lesion pathology',labels,key=key+'select');r=rows[rows.mask_value==val]
        if len(r):st.table(r.T.rename(columns={r.index[0]:'Value'}));st.caption('Source mapping: '+('reviewed' if confirmed and str(r.iloc[0].verified).lower() in ('true','1','yes') else 'unverified'))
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
