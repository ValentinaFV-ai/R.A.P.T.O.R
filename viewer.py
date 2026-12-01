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
    components.html("""<style>body{margin:0;font:14px system-ui;color:#667085}#stage{position:relative}#tip{position:absolute;z-index:2;box-sizing:border-box;max-width:min(300px,90%);max-height:95%;overflow:auto;overflow-wrap:anywhere;background:#111827;color:white;border:1px solid #64748b;border-radius:8px;padding:12px;pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}canvas{display:block;width:100%;height:390px;object-fit:contain;background:#111;touch-action:none}input{width:100%;accent-color:#28865c}#info{min-height:55px;padding:8px;white-space:pre-wrap}#legend{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0}</style><div id="legend"></div><div id="status">Preloading MRI stack…</div><input id="slider" type="range" disabled><div id="stage"><canvas id="view" tabindex="0"></canvas><div id="tip" hidden></div></div><div id="info">Hover or tap a mask for pathology. Scroll or drag vertically to navigate.</div><script>const data="""+payload+""";const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),slider=document.getElementById('slider'),status=document.getElementById('status'),info=document.getElementById('info'),legend=document.getElementById('legend');const hit=document.createElement('canvas'),hc=hit.getContext('2d',{willReadFrequently:true});const tip=document.getElementById('tip');let index=data.initial,ready=false;for(const [n,d,c] of data.layers){let el=document.createElement('span');el.textContent='■ '+n;el.style.color='rgb('+c.join(',')+')';legend.append(el)}function load(s){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/png;base64,'+s})}let frames;function draw(n){if(!ready)return;tip.hidden=true;index=Math.max(0,Math.min(frames.length-1,n));let [im,hm]=frames[index];if(canvas.width!==im.width||canvas.height!==im.height){canvas.width=hit.width=im.width;canvas.height=hit.height=im.height}ctx.drawImage(im,0,0);hc.drawImage(hm,0,0);slider.value=index;status.textContent='Axial slice '+(index+1)+' / '+frames.length;info.textContent='Hover or tap a mask for pathology.'}Promise.all(data.frames.map(f=>Promise.all(f.map(load)))).then(f=>{frames=f;ready=true;slider.max=f.length-1;slider.min=0;slider.disabled=false;draw(index)}).catch(()=>status.textContent='MRI preload failed.');slider.oninput=()=>draw(+slider.value);canvas.addEventListener('wheel',e=>{e.preventDefault();draw(index+Math.sign(e.deltaY))},{passive:false});canvas.onkeydown=e=>{if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();draw(index+(e.key==='ArrowUp'?1:-1))}};function inspect(e){if(!ready)return;let r=canvas.getBoundingClientRect(),scale=Math.min(r.width/canvas.width,r.height/canvas.height),x=Math.floor((e.clientX-r.left-(r.width-canvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-canvas.height*scale)/2)/scale);if(x<0||y<0||x>=canvas.width||y>=canvas.height){tip.hidden=true;return;}let p=hc.getImageData(x,y,1,1).data;let found=data.layers.filter((_,i)=>i<24&&(p[Math.floor(i/8)]&(1<<(i%8))));info.textContent=found.map(l=>l[0]+': '+l[1]).join(' | ')||'No segmentation at this pixel.';let lesions=found.filter(l=>l[0]!=='Prostate gland');tip.hidden=!lesions.length;if(lesions.length){tip.textContent=lesions.map(l=>l[0]+'\\n'+l[1].split(' | ').join('\\n')).join('\\n\\n');const stage=document.getElementById('stage').getBoundingClientRect(),px=e.clientX-stage.left,py=e.clientY-stage.top,w=tip.offsetWidth,h=tip.offsetHeight;let left=px+14,top=py+14;if(left+w>stage.width-4)left=px-w-14;if(top+h>stage.height-4)top=py-h-14;tip.style.left=Math.max(4,Math.min(left,stage.width-w-4))+'px';tip.style.top=Math.max(4,Math.min(top,stage.height-h-4))+'px'}}let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={y:e.clientY,i:index};inspect(e)};canvas.onpointermove=e=>{if(drag&&e.pointerType!=='mouse'){draw(drag.i+Math.trunc((drag.y-e.clientY)/12))}else inspect(e)};canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointercancel=()=>{drag=null;tip.hidden=true};canvas.onpointerleave=e=>{if(e.pointerType==='mouse')tip.hidden=true};</script>""",height=540,scrolling=False)

def volume(im, label=None):
    unit=im.header.get_xyzt_units()[0]
    scale={'mm':1,'meter':1000,'micron':.001}.get(unit)
    if scale is None: return 'Volume unavailable (unknown spatial units)'
    a=im.get_fdata(); n=np.count_nonzero(a>0 if label is None else a==label)
    v=n*abs(np.linalg.det(im.affine[:3,:3]))*scale**3
    return f'Segmentation volume: {v:.1f} mm³ ({v/1000:.3f} mL)'

def viewer(pathology=None,zones=None):
    from integration import patient_summary
    from pathlib import Path
    st.subheader('Interactive MRI and pathology')
    st.caption('Scroll or drag to change slices. Hover or tap a lesion for pathology and native-mask volume. Colors identify segmentation sources, not diagnoses.')
    source=st.radio('Imaging source',['Bundled example patient MRI','Upload custom patient'])
    seq=st.selectbox('Sequence',['T2-weighted','High-b DWI','ADC'])
    root=Path(__file__).parent/'data/example_case'
    example=source.startswith('Bundled')
    try:
        if example:
            pid='P-10104751'; im=nib.as_closest_canonical(nib.load(root/({'T2-weighted':'t2.nii.gz','High-b DWI':'dwi.nii.gz','ADC':'adc.nii.gz'}[seq])))
            specs=[('Prostate gland','gland.nii.gz',(0,100,255)),('Original PROMIS lesion','lesion_a1.nii.gz',(255,0,0)),('Clara segmentation','clara_lesion.nii.gz',(230,170,0))]
            masks=[(name,nib.load(root/file),color,None,'A1') for name,file,color in specs]
        else:
            pid=st.text_input('Patient ID (exact CSV identifier)'); f=st.file_uploader('MRI sequence (.nii or .nii.gz)',type=['nii','gz']); m=st.file_uploader('Integer lesion mask (.nii or .nii.gz)',type=['nii','gz']); g=st.file_uploader('Optional gland mask',type=['nii','gz'])
            if not f or not m:return
            im=nifti(f); native=nifti(m); masks=[]
            if g:masks.append(('Prostate gland',nifti(g),(0,100,255),None,''))
            vals=np.unique(native.get_fdata());
            if not np.all(np.isfinite(vals)) or not np.all(vals==np.floor(vals)):raise ValueError('Mask must contain integer labels.')
            for i,val in enumerate(vals[vals>0]):
                lid=st.text_input(f'CSV lesion ID for mask label {int(val)}',str(int(val)),key=f'lid{val}')
                masks.append((f'Lesion {lid}',native,[(255,0,0),(230,170,0),(0,200,0)][i%3],val,lid))
        a=im.get_fdata(dtype=np.float32); layers=[]; initial=np.zeros(a.shape,bool)
        for name,native,color,val,lid in masks:
            if not st.checkbox(name,True,key='mask_'+name):continue
            b=native.get_fdata(); binary=nib.Nifti1Image((b>0 if val is None else b==val).astype(np.uint8),native.affine)
            aligned=resample_from_to(binary,im,order=0).get_fdata()>0
            detail='Anatomical gland mask' if name=='Prostate gland' else 'No matched pathology available'
            if name!='Prostate gland':
                if zones is not None:
                    detail=patient_summary(zones,pid) or detail
                if example and pid=='P-10104751' and detail=='No matched pathology available':
                    detail='Patient biopsy: no cancer reported in sampled zones | Gleason: not applicable'
                if pathology is not None:
                    match=pathology[pathology.patient_id==pid]
                    if example:
                        target='clara_lesion.nii.gz' if name=='Clara segmentation' else 'lesion_a1.nii.gz'
                        match=match[match.lesion_mask_path.str.replace('\\','/',regex=False).str.split('/').str[-1]==target]
                    else:match=match[match.lesion_id==lid]
                    if len(match)==1:
                        r=match.iloc[0]; detail=f"{r.get('report','')} | Gleason: {r.get('gleason','') or 'not available'}"
                detail+=' | '+volume(native,val)
                initial |= aligned
            layers.append((aligned,name,color,detail))
        st.caption('Affine resampling only, not registration. Volume uses native mask, not resampled display. Check spatial alignment; segmentation volume is not histologic tumor volume.')
        local_stack(a,layers,int(np.argmax(initial.sum(axis=(0,1)))) if initial.any() else a.shape[2]//2)
        for _,name,_,detail in layers:
            if name!='Prostate gland':st.write(name+': '+detail)
    except Exception as e:st.error(f'Unable to load MRI: {e}')
