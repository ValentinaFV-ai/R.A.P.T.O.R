import io
import gzip
import ast
import json
import re
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import nibabel as nib
import plotly.graph_objects as go
import streamlit as st
from skimage.measure import find_contours
from nibabel.processing import resample_from_to
from pipeline import patient_mri_dir
from fast_pipeline import patient_mri_file

FIELDS=['lesion_id','mask_value','biopsy_id','cancer','gleason','report','verified']

@lru_cache(maxsize=96)
def cached_image(path,mtime_ns):
    """Cache canonical NIfTI images across Streamlit reruns."""
    return nib.as_closest_canonical(nib.load(path))

def disk_image(path):
    path=Path(path)
    return cached_image(str(path),path.stat().st_mtime_ns)

def file_token(path):
    path=Path(path)
    return (str(path),path.stat().st_mtime_ns) if path.is_file() else None

@st.cache_resource(show_spinner=False,max_entries=3)
def prepared_case(t2_token,dwi_token,adc_token,gland_token,promis_tokens,clara_tokens,zone_token):
    """Load and align one case once; mask toggles reuse these immutable arrays."""
    def image(token):
        loaded=nib.as_closest_canonical(nib.load(token[0]))
        if len(loaded.shape)==4:
            data=np.asanyarray(loaded.dataobj)[...,-1]
            loaded=nib.Nifti1Image(data,loaded.affine,loaded.header)
        if len(loaded.shape)!=3: raise ValueError(f'{token[0]} is not a 3-D MRI volume')
        return loaded
    def aligned(source,target,order):
        if source.shape==target.shape and np.allclose(source.affine,target.affine,rtol=0,atol=1e-4):
            return np.asanyarray(source.dataobj)
        return np.asanyarray(resample_from_to(source,target,order=order).dataobj)
    def auto_window(array):
        array=np.asarray(array);finite=array[np.isfinite(array)]
        nonzero=finite[np.abs(finite)>1e-8]
        window_values=nonzero if nonzero.size>=100 else finite
        low,high=np.percentile(window_values,[1,99]) if window_values.size else (0,1)
        return np.nan_to_num(np.clip((array-low)/max(high-low,1e-6),0,1)*255).astype(np.uint8)
    t2=image(t2_token);dwi=image(dwi_token);adc=image(adc_token)
    result={'images':{'T2W':auto_window(t2.get_fdata(dtype=np.float32)),
                      'DWI':auto_window(aligned(dwi,t2,1)),
                      'ADC':auto_window(aligned(adc,t2,1))},
            'promis':[],'clara':[],'gland':None,'zones':None,
            'voxel_volume':abs(np.linalg.det(t2.affine[:3,:3]))}
    for destination,tokens in [('promis',promis_tokens),('clara',clara_tokens)]:
        for token in tokens:
            native=image(token);native_data=np.asanyarray(native.dataobj)
            binary=aligned(native,t2,0)>0
            if binary.any():
                native_volume=float(np.count_nonzero(native_data>0)*abs(np.linalg.det(native.affine[:3,:3])))
                result[destination].append((token[0],binary,native_volume))
    gland_image=None
    if gland_token:
        gland_image=image(gland_token)
        result['gland']=aligned(gland_image,t2,0)>0
    if zone_token:
        result['zones']=np.rint(aligned(image(zone_token),t2,0)).astype(np.uint8)
    elif gland_image is not None:
        from fusion_algorithm import label_native
        native_labels=label_native(np.asanyarray(gland_image.dataobj)>0,
                                   nib.aff2axcodes(gland_image.affine),'set1')
        zone_image=nib.Nifti1Image(native_labels,gland_image.affine,gland_image.header)
        result['zones']=np.rint(aligned(zone_image,t2,0)).astype(np.uint8)
    return result

def path_items(value):
    """Return the image paths stored in a CSV cell without assuming a lesion count."""
    if value is None or pd.isna(value) or not str(value).strip():
        return []
    text=str(value).strip()
    if text.startswith('['):
        try: items=json.loads(text)
        except json.JSONDecodeError: items=ast.literal_eval(text)
    else: items=[text]
    if not isinstance(items,list) or not all(isinstance(x,str) and x.strip() for x in items):
        raise ValueError(f'Invalid image path list: {value}')
    return [x.strip() for x in items]

def scan_paths(rows,column,root,pid):
    """Resolve unique scan files by basename in the selected patient's MRI folder."""
    found=[]
    if column not in rows:
        return found
    for value in rows[column]:
        for item in path_items(value):
            path=patient_mri_file(root,pid,item)
            if path not in found: found.append(path)
    return found

def nifti(f):
    raw=f.getvalue()
    if f.name.endswith('.gz'): raw=gzip.decompress(raw)
    im=nib.as_closest_canonical(nib.Nifti1Image.from_bytes(raw))
    if len(im.shape)!=3: raise ValueError('Upload a 3D NIfTI volume, not a 4D series.')
    return im


def _legacy_local_stack(a,layers,initial):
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
        for i,(vol,name,color,detail,style) in enumerate(layers):
            b=vol[:,:,k].T[::-1].astype(bool)
            edge=b & ~binary_erosion(b)
            if style=='fill':
                rgb[b]=rgb[b]*.6+np.array(color)*.4
                rgb[edge]=color
            elif style=='dotted':
                yy,xx=np.indices(edge.shape)
                dots=edge & (((xx+yy)//2)%2==0)
                rgb[dots]=color
            else:
                rgb[edge]=color
            if i<24:hit[:,:,i//8] |= b.astype(np.uint8)*(1<<(i%8))
        frames.append([png(rgb.astype(np.uint8)),png(hit)])
    payload=json.dumps({'frames':frames,'initial':int(initial),'layers':[[n,d,list(c)] for _,n,c,d,_ in layers]}).replace('<','\\u003c')
    components.html("""<style>body{margin:0;font:14px system-ui;color:#667085}#stage{position:relative}#tip{position:absolute;z-index:2;box-sizing:border-box;max-width:min(300px,90%);max-height:95%;overflow:auto;overflow-wrap:anywhere;background:#111827;color:white;border:1px solid #64748b;border-radius:8px;padding:12px;pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}canvas{display:block;width:100%;height:390px;object-fit:contain;background:#111;touch-action:none}input{width:100%;accent-color:#28865c}#info{min-height:55px;padding:8px;white-space:pre-wrap}#legend{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0}</style><div id="legend"></div><div id="status">Preloading MRI stack…</div><input id="slider" type="range" disabled><div id="stage"><canvas id="view" tabindex="0"></canvas><div id="tip" hidden></div></div><div id="info">Hover or tap a mask for pathology. Scroll or drag vertically to navigate.</div><script>const data="""+payload+""";const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),slider=document.getElementById('slider'),status=document.getElementById('status'),info=document.getElementById('info'),legend=document.getElementById('legend');const hit=document.createElement('canvas'),hc=hit.getContext('2d',{willReadFrequently:true});const tip=document.getElementById('tip');let index=data.initial,ready=false;for(const [n,d,c] of data.layers){let el=document.createElement('span');el.textContent='■ '+n;el.style.color='rgb('+c.join(',')+')';legend.append(el)}function load(s){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/png;base64,'+s})}let frames;function draw(n){if(!ready)return;tip.hidden=true;index=Math.max(0,Math.min(frames.length-1,n));let [im,hm]=frames[index];if(canvas.width!==im.width||canvas.height!==im.height){canvas.width=hit.width=im.width;canvas.height=hit.height=im.height}ctx.drawImage(im,0,0);hc.drawImage(hm,0,0);slider.value=index;status.textContent='Axial slice '+(index+1)+' / '+frames.length;info.textContent='Hover or tap a mask for pathology.'}Promise.all(data.frames.map(f=>Promise.all(f.map(load)))).then(f=>{frames=f;ready=true;slider.max=f.length-1;slider.min=0;slider.disabled=false;draw(index)}).catch(()=>status.textContent='MRI preload failed.');slider.oninput=()=>draw(+slider.value);canvas.addEventListener('wheel',e=>{e.preventDefault();draw(index+Math.sign(e.deltaY))},{passive:false});canvas.onkeydown=e=>{if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();draw(index+(e.key==='ArrowUp'?1:-1))}};function inspect(e){if(!ready)return;let r=canvas.getBoundingClientRect(),scale=Math.min(r.width/canvas.width,r.height/canvas.height),x=Math.floor((e.clientX-r.left-(r.width-canvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-canvas.height*scale)/2)/scale);if(x<0||y<0||x>=canvas.width||y>=canvas.height){tip.hidden=true;return;}let p=hc.getImageData(x,y,1,1).data;let found=data.layers.filter((_,i)=>i<24&&(p[Math.floor(i/8)]&(1<<(i%8))));info.textContent=found.map(l=>l[0]+': '+l[1]).join(' | ')||'No segmentation at this pixel.';let lesions=found.filter(l=>l[0]!=='Prostate gland');tip.hidden=!lesions.length;if(lesions.length){tip.textContent=lesions.map(l=>l[0]+'\\n'+l[1].split(' | ').join('\\n')).join('\\n\\n');const stage=document.getElementById('stage').getBoundingClientRect(),px=e.clientX-stage.left,py=e.clientY-stage.top,w=tip.offsetWidth,h=tip.offsetHeight;let left=px+14,top=py+14;if(left+w>stage.width-4)left=px-w-14;if(top+h>stage.height-4)top=py-h-14;tip.style.left=Math.max(4,Math.min(left,stage.width-w-4))+'px';tip.style.top=Math.max(4,Math.min(top,stage.height-h-4))+'px'}}let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={y:e.clientY,i:index};inspect(e)};canvas.onpointermove=e=>{if(drag&&e.pointerType!=='mouse'){draw(drag.i+Math.trunc((drag.y-e.clientY)/12))}else inspect(e)};canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointercancel=()=>{drag=null;tip.hidden=true};canvas.onpointerleave=e=>{if(e.pointerType==='mouse')tip.hidden=true};</script>""",height=540,scrolling=False)

def local_stack(a,layers,initial):
    """Render MRI layers, prioritizing lesion pathology over underlying SBx sectors."""
    import base64
    from PIL import Image
    from scipy.ndimage import binary_erosion
    import streamlit.components.v1 as components

    finite=a[np.isfinite(a)]
    lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
    def png(arr):
        buffer=io.BytesIO()
        Image.fromarray(arr).save(buffer,format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('ascii')

    frames=[]
    for k in range(a.shape[2]):
        gray=np.nan_to_num(np.clip((a[:,:,k].T-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)[::-1]
        rgb=np.repeat(gray[:,:,None],3,axis=2).astype(float)
        hit=np.zeros((*gray.shape,3),np.uint8)
        for i,(vol,name,color,detail,style) in enumerate(layers):
            b=vol[:,:,k].T[::-1].astype(bool)
            edge=b & ~binary_erosion(b)
            if style=='fill':
                rgb[b]=rgb[b]*.6+np.array(color)*.4
                rgb[edge]=color
            elif style=='dotted':
                yy,xx=np.indices(edge.shape)
                rgb[edge & (((xx+yy)//2)%2==0)]=color
            else:
                rgb[edge]=color
            if i<24:
                hit[:,:,i//8] |= b.astype(np.uint8)*(1<<(i%8))
        frames.append([png(rgb.astype(np.uint8)),png(hit)])

    payload=json.dumps({
        'frames':frames,
        'initial':int(initial),
        'layers':[[name,detail,list(color)] for _,name,color,detail,_ in layers],
    }).replace('<','\\u003c')
    html="""
    <style>
    body{margin:0;font:14px system-ui;color:#667085} #stage{position:relative}
    #tip{position:absolute;z-index:2;box-sizing:border-box;max-width:min(320px,90%);max-height:95%;
      overflow:auto;overflow-wrap:anywhere;background:#111827;color:white;border:1px solid #64748b;
      border-radius:8px;padding:12px;pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}
    canvas{display:block;width:100%;height:390px;object-fit:contain;background:#111;touch-action:none}
    input{width:100%;accent-color:#28865c} #info{min-height:55px;padding:8px;white-space:pre-wrap}
    #legend{display:flex;flex-wrap:wrap;gap:12px;margin:6px 0}
    </style>
    <div id="legend"></div><div id="status">Preloading MRI stack…</div>
    <input id="slider" type="range" disabled>
    <div id="stage"><canvas id="view" tabindex="0"></canvas><div id="tip" hidden></div></div>
    <div id="info">Hover or tap a mask for pathology. Scroll or drag vertically to navigate.</div>
    <script>const data="""+payload+""";
    const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),slider=document.getElementById('slider');
    const status=document.getElementById('status'),info=document.getElementById('info'),legend=document.getElementById('legend');
    const hit=document.createElement('canvas'),hc=hit.getContext('2d',{willReadFrequently:true}),tip=document.getElementById('tip');
    let index=data.initial,ready=false,frames;
    for(const [name,detail,color] of data.layers){let el=document.createElement('span');el.textContent='■ '+name;el.style.color='rgb('+color.join(',')+')';legend.append(el)}
    function load(src){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/png;base64,'+src})}
    function draw(n){if(!ready)return;tip.hidden=true;index=Math.max(0,Math.min(frames.length-1,n));let [im,hm]=frames[index];
      if(canvas.width!==im.width||canvas.height!==im.height){canvas.width=hit.width=im.width;canvas.height=hit.height=im.height}
      ctx.drawImage(im,0,0);hc.drawImage(hm,0,0);slider.value=index;status.textContent='Axial slice '+(index+1)+' / '+frames.length;
      info.textContent='Hover or tap a mask for pathology.'}
    Promise.all(data.frames.map(frame=>Promise.all(frame.map(load)))).then(x=>{frames=x;ready=true;slider.max=x.length-1;slider.min=0;slider.disabled=false;draw(index)}).catch(()=>status.textContent='MRI preload failed.');
    slider.oninput=()=>draw(+slider.value);canvas.addEventListener('wheel',e=>{e.preventDefault();draw(index+Math.sign(e.deltaY))},{passive:false});
    canvas.onkeydown=e=>{if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();draw(index+(e.key==='ArrowUp'?1:-1))}};
    function inspect(e){if(!ready)return;let r=canvas.getBoundingClientRect(),scale=Math.min(r.width/canvas.width,r.height/canvas.height);
      let x=Math.floor((e.clientX-r.left-(r.width-canvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-canvas.height*scale)/2)/scale);
      if(x<0||y<0||x>=canvas.width||y>=canvas.height){tip.hidden=true;return}
      let pixel=hc.getImageData(x,y,1,1).data;
      let found=data.layers.filter((_,i)=>i<24&&(pixel[Math.floor(i/8)]&(1<<(i%8))));
      let lesions=found.filter(layer=>layer[0]!=='Prostate gland'&&!layer[0].startsWith('SBx sector'));
      let sectors=found.filter(layer=>layer[0].startsWith('SBx sector'));
      let shown=lesions.length?lesions:sectors;
      info.textContent=shown.map(layer=>layer[0]+': '+layer[1]).join(' | ')||'No segmentation at this pixel.';
      tip.hidden=!shown.length;
      if(shown.length){tip.textContent=shown.map(layer=>layer[0]+'\\n'+layer[1].split(' | ').join('\\n')).join('\\n\\n');
        const stage=document.getElementById('stage').getBoundingClientRect(),px=e.clientX-stage.left,py=e.clientY-stage.top,w=tip.offsetWidth,h=tip.offsetHeight;
        let left=px+14,top=py+14;if(left+w>stage.width-4)left=px-w-14;if(top+h>stage.height-4)top=py-h-14;
        tip.style.left=Math.max(4,Math.min(left,stage.width-w-4))+'px';tip.style.top=Math.max(4,Math.min(top,stage.height-h-4))+'px'}}
    let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={y:e.clientY,i:index};inspect(e)};
    canvas.onpointermove=e=>{if(drag&&e.pointerType!=='mouse')draw(drag.i+Math.trunc((drag.y-e.clientY)/12));else inspect(e)};
    canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointercancel=()=>{drag=null;tip.hidden=true};canvas.onpointerleave=e=>{if(e.pointerType==='mouse')tip.hidden=true};
    </script>"""
    components.html(html,height=540,scrolling=False)

def volume(im, label=None):
    unit=im.header.get_xyzt_units()[0]
    scale={'mm':1,'meter':1000,'micron':.001}.get(unit)
    if scale is None: return 'Volume unavailable (unknown spatial units)'
    a=im.get_fdata(); n=np.count_nonzero(a>0 if label is None else a==label)
    v=n*abs(np.linalg.det(im.affine[:3,:3]))*scale**3
    return f'Segmentation volume: {v:.1f} mm³ ({v/1000:.3f} mL)'

def synchronized_stack(images,layers,initial,names=None,slice_step=1,max_panel_width=384):
    """Render two or three registered image volumes with shared navigation."""
    import base64
    from PIL import Image
    from scipy.ndimage import binary_erosion
    import streamlit.components.v1 as components

    names=list(names or ['T2W','DWI','ADC'])
    panel_count=len(names)
    if panel_count not in (2,3): raise ValueError('The synchronized viewer requires two or three sequences.')
    prepared={}
    for name in names:
        array=images[name]
        if array.dtype==np.uint8: prepared[name]=array
        else:
            finite=array[np.isfinite(array)]
            lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
            prepared[name]=np.nan_to_num(np.clip((array-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)

    def encoded(array,format):
        buffer=io.BytesIO()
        if format=='JPEG': Image.fromarray(array).save(buffer,format='JPEG',quality=72,optimize=False)
        else: Image.fromarray(array).save(buffer,format='PNG',compress_level=1,optimize=False)
        mime='jpeg' if format=='JPEG' else 'png'
        return f'data:image/{mime};base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')

    source_slice_count=images[names[0]].shape[2]
    slice_step=max(1,int(slice_step))
    slice_indices=sorted(set(range(0,source_slice_count,slice_step))|{int(initial),source_slice_count-1})
    initial_frame=slice_indices.index(int(initial))
    frames=[]; gap=6;display_gap=gap
    for k in slice_indices:
        panels=[]
        base_shape=prepared[names[0]][:,:,k].T[::-1].shape
        hit=np.zeros((*base_shape,3),np.uint8)
        rendered=[]
        for name in names:
            gray=prepared[name][:,:,k].T[::-1]
            rendered.append(np.repeat(gray[:,:,None],3,axis=2).astype(float))
        for i,(mask,label,color,detail,style,kind) in enumerate(layers):
            b=mask[:,:,k].T[::-1].astype(bool)
            edge=b & ~binary_erosion(b)
            for rgb in rendered:
                if style=='fill':
                    rgb[b]=rgb[b]*.62+np.array(color)*.38
                    rgb[edge]=color
                elif style=='dotted':
                    yy,xx=np.indices(edge.shape)
                    rgb[edge & (((xx+yy)//2)%2==0)]=color
                else:
                    rgb[edge]=color
            channel={'lesion':0,'sector':1,'gland':2}[kind]
            hit[:,:,channel][b]=i+1
        spacer=np.full((base_shape[0],gap,3),18,np.uint8)
        composite_parts=[];hit_parts=[]
        for panel in range(panel_count):
            if panel:
                composite_parts.append(spacer);hit_parts.append(np.zeros_like(spacer))
            composite_parts.append(rendered[panel]);hit_parts.append(hit)
        composite=np.concatenate(composite_parts,axis=1)
        hit_composite=np.concatenate(hit_parts,axis=1)
        panel_width=base_shape[1]
        if panel_width>max_panel_width:
            factor=max_panel_width/panel_width;size=(round(composite.shape[1]*factor),round(composite.shape[0]*factor))
            display_gap=max(1,round(gap*factor))
            composite=np.asarray(Image.fromarray(composite.astype(np.uint8)).resize(size,Image.Resampling.BILINEAR))
            hit_composite=np.asarray(Image.fromarray(hit_composite).resize(size,Image.Resampling.NEAREST))
        frames.append([encoded(composite.astype(np.uint8),'JPEG'),encoded(hit_composite,'PNG')])

    payload=json.dumps({
        'frames':frames,'initial':initial_frame,'names':names,'gap':display_gap,'panelCount':panel_count,
        'sliceNumbers':[index+1 for index in slice_indices],'sourceSliceCount':source_slice_count,
        'layers':[[label,detail,list(color),kind] for _,label,color,detail,_,kind in layers],
    }).replace('<','\\u003c')
    html="""
    <style>
    body{margin:0;font:14px system-ui;color:#667085} #labels{display:grid;gap:6px;
      font-weight:700;color:#344054;text-align:center;margin:3px 0 7px}
    #stage{position:relative}
    .fullscreen-button{position:absolute;top:7px;width:27px;height:19px;padding:0;border:1px solid #98a2b3;
      border-radius:3px;background:#ffffffd9;color:#344054;font-size:12px;line-height:16px;cursor:pointer;z-index:3}
    .fullscreen-button:hover{background:#fff}
    .link-button{position:absolute;top:7px;width:27px;height:19px;padding:0;border:1px solid #98a2b3;border-radius:3px;
      background:#ffffffd9;color:#344054;font-size:11px;line-height:16px;cursor:pointer;z-index:3}
    .link-button.active{background:#344054;color:white;border-color:#344054}
    #tip{position:absolute;z-index:2;box-sizing:border-box;max-width:min(340px,90%);max-height:95%;overflow:auto;
      overflow-wrap:anywhere;background:#111827;color:white;border:1px solid #64748b;border-radius:8px;padding:12px;
      pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}
    canvas{display:block;width:100%;height:610px;object-fit:contain;background:#111;touch-action:none}
    #fsStage{position:fixed;left:-10000px;top:0;width:1px;height:1px;background:#000}#fsStage:fullscreen{display:block;position:fixed;
      inset:0;width:100vw;height:100vh}#fsStage:fullscreen #fsCanvas{display:block;width:100%;height:100%;object-fit:contain;background:#000;cursor:ns-resize}
    #fsTip{position:absolute;z-index:5;box-sizing:border-box;max-width:min(360px,90vw);max-height:90vh;overflow:auto;
      overflow-wrap:anywhere;background:#111827ed;color:white;border:1px solid #64748b;border-radius:8px;padding:12px;
      pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}
    input{width:100%;accent-color:#28865c} #info{min-height:48px;padding:8px;white-space:pre-wrap}
    #legend{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0}
    #windowControls{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:4px 0 7px;color:#344054}
    #windowControls select,#windowControls button{padding:5px 9px;border:1px solid #98a2b3;border-radius:5px;background:#f8fafc;color:#344054}
    #windowControls button.active{background:#344054;color:white;border-color:#344054}
    #windowControls input{width:150px}#windowControls output{display:inline-block;min-width:36px;font-variant-numeric:tabular-nums}
    #shortcutHelp{font-size:12px;color:#667085;margin:2px 0 6px}
    </style><div id="legend"></div><div id="status">Preloading synchronized MRI stack…</div>
    <div id="windowControls"><label>Adjust <select id="windowPanel"></select></label>
    <label>Window <input id="windowWidth" type="range" min="25" max="400" value="100"><output id="windowValue">100</output></label>
    <label>Level <input id="windowLevel" type="range" min="-80" max="80" value="0"><output id="levelValue">0</output></label>
    <button id="zoomOut">Zoom −</button><button id="zoomIn">Zoom +</button><button id="panMode">Pan: off</button><button id="resetWindow">Reset selected</button><button id="autoWindow">Auto window all</button></div>
    <div id="shortcutHelp">🔗 links slice/zoom/pan · Click a panel to select it · Scroll: slices · Ctrl/⌘ + scroll: window · Ctrl/⌘ + Shift + scroll: level · Alt/⌥ + scroll: zoom · Drag: width/level · Pan mode or Shift/right-drag: move · +/−: zoom · P: pan · R: reset</div>
    <input id="slider" type="range" disabled><div id="labels"></div>
    <div id="stage"><canvas id="view" tabindex="0"></canvas><div id="tip" hidden></div></div>
    <div id="fsStage"><canvas id="fsCanvas" tabindex="0"></canvas><div id="fsTip" hidden></div></div>
    <div id="info">Hover or tap an overlay for pathology. Scroll or drag vertically to move all three sequences together.</div>
    <script>const data="""+payload+""";
    const canvas=document.getElementById('view'),ctx=canvas.getContext('2d'),slider=document.getElementById('slider');
    const stage=document.getElementById('stage');
    const fsStage=document.getElementById('fsStage'),fsCanvas=document.getElementById('fsCanvas'),fsContext=fsCanvas.getContext('2d'),fsTip=document.getElementById('fsTip');let fullscreenPanel=null;
    const status=document.getElementById('status'),info=document.getElementById('info'),legend=document.getElementById('legend');
    window.addEventListener('error',event=>{status.textContent='Viewer error: '+event.message});
    const hit=document.createElement('canvas'),hc=hit.getContext('2d',{willReadFrequently:true}),tip=document.getElementById('tip');
    const panelSelect=document.getElementById('windowPanel'),widthSlider=document.getElementById('windowWidth'),levelSlider=document.getElementById('windowLevel');
    let index=data.initial,indices=Array(data.panelCount).fill(data.initial),linked=true,ready=false,frames,widths=Array(data.panelCount).fill(100),levels=Array(data.panelCount).fill(0),zooms=Array(data.panelCount).fill(1),panXs=Array(data.panelCount).fill(0),panYs=Array(data.panelCount).fill(0),selectedPanel=0,panMode=false;
    document.getElementById('labels').style.gridTemplateColumns='repeat('+data.panelCount+',1fr)';
    data.names.forEach((name,panel)=>{let span=document.createElement('span');span.textContent=name;document.getElementById('labels').append(span);
      let option=document.createElement('option');option.value=panel;option.textContent=name;panelSelect.append(option);
      let link=document.createElement('button');link.className='link-button active';link.dataset.panel=panel;link.textContent='🔗';
      link.style.right='calc('+((data.panelCount-panel-1)*100/data.panelCount)+'% + 38px)';stage.append(link);
      let full=document.createElement('button');full.className='fullscreen-button';full.dataset.panel=panel;full.textContent='⛶';
      full.style.right='calc('+((data.panelCount-panel-1)*100/data.panelCount)+'% + 7px)';stage.append(full)});
    document.querySelectorAll('.fullscreen-button').forEach(button=>button.title='Fullscreen '+data.names[+button.dataset.panel]);
    function updateLinkButtons(){document.querySelectorAll('.link-button').forEach(button=>{button.classList.toggle('active',linked);
      button.textContent='🔗';button.title=linked?'Unlink registered images':'Link registered images'})}
    function setLinked(value,panel=selectedPanel){selectedPanel=panel;linked=value;if(linked){index=indices[selectedPanel];indices=Array(data.panelCount).fill(index);
        let zoom=zooms[selectedPanel],px=panXs[selectedPanel],py=panYs[selectedPanel];zooms=Array(data.panelCount).fill(zoom);panXs=Array(data.panelCount).fill(px);panYs=Array(data.panelCount).fill(py)}
      else index=indices[selectedPanel];updateLinkButtons();updateWindowControls();draw(index)}
    document.querySelectorAll('.link-button').forEach(button=>button.onclick=()=>setLinked(!linked,+button.dataset.panel));
    updateLinkButtons();
    let sectorLegend=false;for(const [name,detail,color,kind] of data.layers){if(kind==='sector'&&sectorLegend)continue;
      if(kind==='sector')sectorLegend=true;let el=document.createElement('span');el.textContent=kind==='sector'?'··· 20-core systematic biopsy':'■ '+name;
      el.style.color='rgb('+color.join(',')+')';legend.append(el)}
    function load(src){return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=src})}
    function renderFullscreen(){if(fullscreenPanel===null||!ready)return;fsTip.hidden=true;const gap=data.gap,panelWidth=(canvas.width-(data.panelCount-1)*gap)/data.panelCount;
      fsCanvas.width=panelWidth;fsCanvas.height=canvas.height;fsContext.drawImage(canvas,fullscreenPanel*(panelWidth+gap),0,panelWidth,canvas.height,0,0,panelWidth,canvas.height)}
    function openFullscreen(panel){fullscreenPanel=panel;selectedPanel=panel;index=indices[panel];updateWindowControls();renderFullscreen();if(fsStage.requestFullscreen)fsStage.requestFullscreen();fsCanvas.focus()}
    document.querySelectorAll('.fullscreen-button').forEach(button=>button.onclick=()=>openFullscreen(+button.dataset.panel));
    function updateWindowControls(){panelSelect.value=selectedPanel;widthSlider.value=widths[selectedPanel];levelSlider.value=levels[selectedPanel];
      document.getElementById('windowValue').value=Math.round(widths[selectedPanel]);document.getElementById('levelValue').value=Math.round(levels[selectedPanel])}
    panelSelect.onchange=()=>{selectedPanel=+panelSelect.value;index=indices[selectedPanel];updateWindowControls();if(ready)draw(index)};
    widthSlider.oninput=()=>{widths[selectedPanel]=+widthSlider.value;updateWindowControls();draw(index)};
    levelSlider.oninput=()=>{levels[selectedPanel]=+levelSlider.value;updateWindowControls();draw(index)};
    function changeZoom(factor){let value=Math.max(.5,Math.min(8,zooms[selectedPanel]*factor));if(linked)zooms=Array(data.panelCount).fill(value);else zooms[selectedPanel]=value;draw(index)}
    document.getElementById('zoomOut').onclick=()=>changeZoom(.85);document.getElementById('zoomIn').onclick=()=>changeZoom(1.18);
    function setPanMode(value){panMode=value;let button=document.getElementById('panMode');button.textContent='Pan: '+(panMode?'on':'off');button.classList.toggle('active',panMode)}
    document.getElementById('panMode').onclick=()=>setPanMode(!panMode);
    document.getElementById('resetWindow').onclick=()=>{widths[selectedPanel]=100;levels[selectedPanel]=0;if(linked){zooms=Array(data.panelCount).fill(1);panXs=Array(data.panelCount).fill(0);panYs=Array(data.panelCount).fill(0)}
      else{zooms[selectedPanel]=1;panXs[selectedPanel]=panYs[selectedPanel]=0}updateWindowControls();draw(index)};
    document.getElementById('autoWindow').onclick=()=>{widths=Array(data.panelCount).fill(100);levels=Array(data.panelCount).fill(0);updateWindowControls();draw(index)};
    document.addEventListener('fullscreenchange',()=>{if(document.fullscreenElement!==fsStage){fullscreenPanel=null;fsTip.hidden=true}});
    function draw(n){if(!ready)return;tip.hidden=true;index=Math.max(0,Math.min(frames.length-1,n));
      if(!frames[index]){status.textContent='Loading slice '+(index+1)+'…';return}
      if(linked)indices=Array(data.panelCount).fill(index);else indices[selectedPanel]=index;
      if(indices.some(value=>!frames[value])){status.textContent='Loading selected slice…';return}
      let [sizingImage]=frames[indices[0]],im=sizingImage;
      if(canvas.width!==im.width||canvas.height!==im.height){canvas.width=hit.width=im.width;canvas.height=hit.height=im.height}
      ctx.fillStyle='#111';ctx.fillRect(0,0,canvas.width,canvas.height);hc.clearRect(0,0,hit.width,hit.height);const panelWidth=(im.width-(data.panelCount-1)*data.gap)/data.panelCount;
      for(let panel=0;panel<data.panelCount;panel++){let [panelImage,panelHit]=frames[indices[panel]];const x=panel*(panelWidth+data.gap),zoom=zooms[panel],dw=panelWidth*zoom,dh=panelImage.height*zoom;
        const dx=x+(panelWidth-dw)/2+panXs[panel],dy=(panelImage.height-dh)/2+panYs[panel];ctx.save();ctx.beginPath();ctx.rect(x,0,panelWidth,panelImage.height);ctx.clip();
        ctx.filter='brightness('+(100-levels[panel])+'%) contrast('+(10000/widths[panel])+'%)';
        ctx.drawImage(panelImage,x,0,panelWidth,panelImage.height,dx,dy,dw,dh);ctx.restore();hc.save();hc.beginPath();hc.rect(x,0,panelWidth,panelImage.height);hc.clip();
        hc.drawImage(panelHit,x,0,panelWidth,panelHit.height,dx,dy,dw,dh);hc.restore()}
      slider.value=index;status.textContent=(linked?'Linked slice '+data.sliceNumbers[index]:data.names[selectedPanel]+' slice '+data.sliceNumbers[index])+' / '+data.sourceSliceCount+
        ' · '+data.names[selectedPanel]+' W '+Math.round(widths[selectedPanel])+' / L '+Math.round(levels[selectedPanel])+' · Zoom '+zooms[selectedPanel].toFixed(2)+'×';
      info.textContent='Hover or tap an overlay for pathology.';renderFullscreen()}
    frames=Array(data.frames.length);
    Promise.all(data.frames[index].map(load)).then(first=>{
      frames[index]=first;ready=true;draw(index);status.textContent='Showing selected slice · loading remaining slices…';
      return Promise.all(data.frames.map((frame,i)=>i===index?Promise.resolve(first):Promise.all(frame.map(load))));
    }).then(x=>{frames=x;slider.max=x.length-1;slider.min=0;slider.disabled=false;draw(index)})
      .catch(error=>status.textContent='MRI preload failed: '+(error&&error.message?error.message:'image decode error'));
    slider.oninput=()=>draw(+slider.value);
    function wheelPanel(e,fixedPanel=null){e.preventDefault();if(fixedPanel===null){let r=canvas.getBoundingClientRect();
        fixedPanel=Math.max(0,Math.min(data.panelCount-1,Math.floor((e.clientX-r.left)/(r.width/data.panelCount))))}
      selectedPanel=fixedPanel;let direction=Math.sign(e.deltaY);
      index=indices[selectedPanel];if(e.altKey){changeZoom(direction>0?.88:1.14)}
      else if(e.ctrlKey||e.metaKey){if(e.shiftKey)levels[selectedPanel]=Math.max(-80,Math.min(80,levels[selectedPanel]+direction*4));
        else widths[selectedPanel]=Math.max(25,Math.min(400,widths[selectedPanel]+direction*12));
        updateWindowControls();draw(index)}else draw(index+direction)}
    canvas.addEventListener('wheel',e=>wheelPanel(e),{passive:false});
    fsCanvas.addEventListener('wheel',e=>wheelPanel(e,fullscreenPanel===null?selectedPanel:fullscreenPanel),{passive:false});
    function keyboard(e){let key=e.key.toLowerCase();if(['arrowup','arrowdown'].includes(key)){e.preventDefault();draw(index+(key==='arrowup'?1:-1))}
      else if(['1','2','3'].includes(key)&&(+key-1)<data.panelCount){selectedPanel=+key-1;index=indices[selectedPanel];updateWindowControls();draw(index)}
      else if(key==='+'||key==='='){changeZoom(1.18)}else if(key==='-'||key==='_'){changeZoom(.85)}else if(key==='p'){setPanMode(!panMode)}
      else if(key==='r'){widths[selectedPanel]=100;levels[selectedPanel]=0;if(linked){zooms=Array(data.panelCount).fill(1);panXs=Array(data.panelCount).fill(0);panYs=Array(data.panelCount).fill(0)}
        else{zooms[selectedPanel]=1;panXs[selectedPanel]=panYs[selectedPanel]=0}updateWindowControls();draw(index)}
      else if(key==='a'){widths=Array(data.panelCount).fill(100);levels=Array(data.panelCount).fill(0);updateWindowControls();draw(index)}}
    canvas.onkeydown=keyboard;fsCanvas.onkeydown=keyboard;
    function inspect(e){if(!ready)return;let r=canvas.getBoundingClientRect(),scale=Math.min(r.width/canvas.width,r.height/canvas.height);
      let x=Math.floor((e.clientX-r.left-(r.width-canvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-canvas.height*scale)/2)/scale);
      if(x<0||y<0||x>=canvas.width||y>=canvas.height){tip.hidden=true;return} let pixel=hc.getImageData(x,y,1,1).data;
      let layerIndex=pixel[0]||pixel[1]||pixel[2],layer=layerIndex?data.layers[layerIndex-1]:null;
      info.textContent=layer?layer[0]+': '+layer[1]:'No segmentation at this pixel.';tip.hidden=!layer;
      if(layer){tip.textContent=layer[0]+'\\n'+layer[1].split(' | ').join('\\n');const stage=document.getElementById('stage').getBoundingClientRect();
        let px=e.clientX-stage.left,py=e.clientY-stage.top,w=tip.offsetWidth,h=tip.offsetHeight,left=px+14,top=py+14;
        if(left+w>stage.width-4)left=px-w-14;if(top+h>stage.height-4)top=py-h-14;
        tip.style.left=Math.max(4,Math.min(left,stage.width-w-4))+'px';tip.style.top=Math.max(4,Math.min(top,stage.height-h-4))+'px'}}
    function inspectFullscreen(e){if(!ready||fullscreenPanel===null)return;let r=fsCanvas.getBoundingClientRect(),scale=Math.min(r.width/fsCanvas.width,r.height/fsCanvas.height);
      let x=Math.floor((e.clientX-r.left-(r.width-fsCanvas.width*scale)/2)/scale),y=Math.floor((e.clientY-r.top-(r.height-fsCanvas.height*scale)/2)/scale);
      if(x<0||y<0||x>=fsCanvas.width||y>=fsCanvas.height){fsTip.hidden=true;return}const panelWidth=(canvas.width-(data.panelCount-1)*data.gap)/data.panelCount;
      let sourceX=Math.floor(fullscreenPanel*(panelWidth+data.gap)+x),pixel=hc.getImageData(sourceX,y,1,1).data;
      let layerIndex=pixel[0]||pixel[1]||pixel[2],layer=layerIndex?data.layers[layerIndex-1]:null;fsTip.hidden=!layer;
      if(layer){fsTip.textContent=layer[0]+'\\n'+layer[1].split(' | ').join('\\n');let stage=fsStage.getBoundingClientRect(),px=e.clientX-stage.left,py=e.clientY-stage.top;
        let left=px+16,top=py+16,w=fsTip.offsetWidth,h=fsTip.offsetHeight;if(left+w>stage.width-6)left=px-w-16;if(top+h>stage.height-6)top=py-h-16;
        fsTip.style.left=Math.max(6,Math.min(left,stage.width-w-6))+'px';fsTip.style.top=Math.max(6,Math.min(top,stage.height-h-6))+'px'}}
    fsCanvas.onpointermove=inspectFullscreen;fsCanvas.onpointerleave=()=>fsTip.hidden=true;
    let drag=null;canvas.oncontextmenu=e=>e.preventDefault();canvas.onpointerdown=e=>{canvas.focus();canvas.setPointerCapture(e.pointerId);let r=canvas.getBoundingClientRect();
      let relative=Math.max(0,Math.min(r.width-1,e.clientX-r.left)),panel=Math.min(data.panelCount-1,Math.floor(relative/(r.width/data.panelCount)));
      selectedPanel=panel;index=indices[panel];updateWindowControls();drag={x:e.clientX,y:e.clientY,i:index,panel:panel,width:widths[panel],level:levels[panel],
        panX:panXs[panel],panY:panYs[panel],scaleX:canvas.width/r.width,scaleY:canvas.height/r.height,
        mode:(panMode||e.shiftKey||e.button!==0)?'pan':'window',type:e.pointerType};inspect(e)};
    canvas.onpointermove=e=>{if(drag&&drag.type==='mouse'){let dx=e.clientX-drag.x,dy=e.clientY-drag.y;
        if(drag.mode==='pan'){let px=drag.panX+dx*drag.scaleX,py=drag.panY+dy*drag.scaleY;if(linked){panXs=Array(data.panelCount).fill(px);panYs=Array(data.panelCount).fill(py)}
          else{panXs[drag.panel]=px;panYs[drag.panel]=py}}
        else{widths[drag.panel]=Math.max(25,Math.min(400,drag.width+dx));levels[drag.panel]=Math.max(-80,Math.min(80,drag.level+dy/2));updateWindowControls()}
        draw(index)}else if(drag){draw(drag.i+Math.trunc((drag.y-e.clientY)/12))}else inspect(e)};
    canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointercancel=()=>{drag=null;tip.hidden=true};canvas.onpointerleave=e=>{if(e.pointerType==='mouse')tip.hidden=true};
    </script>"""
    components.html(html,height=820,scrolling=False)

def _grade_group(primary,secondary):
    primary=pd.to_numeric(primary,errors='coerce');secondary=pd.to_numeric(secondary,errors='coerce')
    if pd.isna(primary) or pd.isna(secondary): return None
    return {(3,3):1,(3,4):2,(4,3):3,(4,4):4,(3,5):4,(5,3):4,
            (4,5):5,(5,4):5,(5,5):5}.get((int(primary),int(secondary)))

def _record_pathology_label(record):
    outcome=str(record.get('biopsy_outcome',record.get('report',''))).casefold()
    if 'negative' in outcome or 'no cancer' in outcome: return 'Benign'
    direct=pd.to_numeric(record.get('grade_group'),errors='coerce')
    if not pd.isna(direct) and 1<=int(direct)<=5: return f'GG{int(direct)}'
    patterns=' '.join(str(record.get(field,'')) for field in
                      ('gleason','highest_observed_gleason_patterns'))
    groups=[_grade_group(a,b) for a,b in re.findall(r'([3-5])\s*\+\s*([3-5])',patterns)]
    groups=[group for group in groups if group is not None]
    if groups: return f'GG{max(groups)}'
    return 'Pathology unavailable'

def sector_detail(zones,pid,zone_id):
    if zones is None or zones.empty or 'patient_id' not in zones:
        return 'Pathology unavailable'
    rows=zones[(zones.patient_id.astype(str)==str(pid)) &
               (pd.to_numeric(zones.zone_id,errors='coerce')==zone_id)]
    if rows.empty:
        return 'Pathology unavailable'
    row=rows.iloc[0]
    sampled=pd.to_numeric(row.get('samtaken'),errors='coerce')==1
    cancer=pd.to_numeric(row.get('zprescancer'),errors='coerce')==1 if sampled else False
    if not sampled: return 'Not sampled'
    if not cancer: return 'Benign'
    group=_grade_group(row.get('zprimgleason'),row.get('zsecondgleason'))
    return f'GG{group}' if group else 'Pathology unavailable'

SECTOR_NAMES={
    1:'Left paramedian anterior — apex',2:'Left paramedian anterior — base',
    3:'Right paramedian anterior — apex',4:'Right paramedian anterior — base',
    5:'Midline — apex',6:'Midline — base',
    7:'Left medial anterior — apex',8:'Left medial anterior — base',
    9:'Right medial anterior — apex',10:'Right medial anterior — base',
    11:'Left lateral',12:'Right lateral',
    13:'Left paramedian posterior — apex',14:'Left paramedian posterior — base',
    15:'Right paramedian posterior — apex',16:'Right paramedian posterior — base',
    17:'Left medial posterior — apex',18:'Left medial posterior — base',
    19:'Right medial posterior — apex',20:'Right medial posterior — base',
}

def sector_table(zones,pid):
    rows=[]
    patient=zones[zones.patient_id.astype(str)==str(pid)] if zones is not None and not zones.empty and 'patient_id' in zones else pd.DataFrame()
    for zone_id in range(1,21):
        match=patient[pd.to_numeric(patient.zone_id,errors='coerce')==zone_id] if not patient.empty and 'zone_id' in patient else pd.DataFrame()
        record=match.iloc[0] if not match.empty else {}
        sampled=pd.to_numeric(record.get('samtaken'),errors='coerce')==1
        cancer=pd.to_numeric(record.get('zprescancer'),errors='coerce')==1 if sampled else False
        primary=str(record.get('zprimgleason','')).strip(); secondary=str(record.get('zsecondgleason','')).strip()
        rows.append({'Sector':zone_id,'Sector name':SECTOR_NAMES[zone_id],
                     'Sampled':'Yes' if sampled else 'No',
                     'Pathology':'Cancer' if cancer else ('No cancer' if sampled else 'Not sampled'),
                     'Gleason':f'{primary}+{secondary}' if cancer and primary and secondary else ''})
    return pd.DataFrame(rows)

def _legacy_viewer(pathology=None,zones=None,radiology=None):
    from integration import patient_summary
    st.subheader('Interactive MRI and pathology')
    st.caption('Scroll or drag to change slices. Hover or tap a lesion for pathology and native-mask volume. Colors identify segmentation sources, not diagnoses.')
    app_root=Path(__file__).parent
    sources=['Dataset scan','Upload custom patient'] if radiology is not None and not radiology.empty else ['Upload custom patient']
    source=st.radio('Imaging source',sources)
    try:
        if source=='Dataset scan':
            required={'patientID','scandate'}
            if not required<=set(radiology):
                raise ValueError('Radiology data must contain patientID and scandate columns.')
            patients=sorted(x for x in radiology.patientID.astype(str).unique() if x)
            if not patients:
                st.warning('No patients are available in the radiology data.'); return
            pid=st.selectbox('Patient ID',patients)
            patient_rows=radiology[radiology.patientID.astype(str)==pid]
            dates=sorted(x for x in patient_rows.scandate.astype(str).unique() if x)
            if not dates:
                st.warning(f'No scan dates are available for {pid}.'); return
            scan_date=st.selectbox('Scan date',dates)
            rows=patient_rows[patient_rows.scandate.astype(str)==scan_date]

            sequences=[]
            for column,label in [('t2_path','T2-weighted'),('dwi_path','High-b DWI'),('adc_path','ADC')]:
                for path in scan_paths(rows,column,app_root,pid):
                    sequences.append((f'{label} — {path.name}',path))
            if not sequences:
                st.warning('No MRI sequence paths are available for this scan.'); return
            sequence_labels=[x[0] for x in sequences]
            sequence_label=st.selectbox('MRI sequence / file',sequence_labels)
            sequence_path=dict(sequences)[sequence_label]
            if not sequence_path.is_file():
                st.warning(f'MRI file is listed but was not found: {sequence_path}'); return
            im=nib.as_closest_canonical(nib.load(sequence_path))

            existing=scan_paths(rows,'existing_lesion_paths',app_root,pid)
            clara=scan_paths(rows,'clara_lesion_path',app_root,pid)
            if not existing:
                st.warning('No existing PROMIS lesions are available for this scan.')
            available={}
            if existing: available['PROMIS provided lesions']=existing
            if clara: available['Clara lesions']=clara

            masks=[]; zone_native=None
            glands=scan_paths(rows,'gland_path',app_root,pid)
            if glands:
                if glands[0].is_file(): masks.append(('Prostate gland',nib.load(glands[0]),(0,100,255),None,'','gland'))
                else: st.warning(f'Gland mask is listed but was not found: {glands[0]}')
            zone_paths=scan_paths(rows,'wp_cores_path',app_root,pid)
            default_zone_path=patient_mri_dir(app_root,pid)/'wp_map.nii.gz'
            if not zone_paths and default_zone_path.is_file(): zone_paths=[default_zone_path]
            if zone_paths and zone_paths[0].is_file():
                zone_native=nib.load(zone_paths[0])
            elif glands and glands[0].is_file():
                from fusion_algorithm import label_native
                gland_image=nib.load(glands[0]); gland=np.asanyarray(gland_image.dataobj)>0
                zone_labels=label_native(gland,nib.aff2axcodes(gland_image.affine),'set1')
                zone_native=nib.Nifti1Image(zone_labels,gland_image.affine,gland_image.header)
            if available:
                lesion_source=st.selectbox('Lesion source',list(available))
                candidates=[]
                for path in available[lesion_source]:
                    if not path.is_file():
                        st.warning(f'Lesion mask is listed but was not found: {path}'); continue
                    native=nib.load(path); data=np.asanyarray(native.dataobj)
                    if data.ndim!=3 or not np.isfinite(data).all():
                        st.warning(f'Lesion mask is not a finite 3-D image: {path}'); continue
                    if lesion_source=='Clara lesions':
                        from scipy.ndimage import label as component_labels
                        components,count=component_labels(data>0,structure=np.ones((3,3,3),dtype=np.uint8))
                        for component in range(1,count+1):
                            candidates.append((f'{path.name} — component {component}',native,components,component,path))
                    else:
                        candidates.append((path.name,native,data,None,path))
                if candidates:
                    labels=[x[0] for x in candidates]
                    selected=st.selectbox('Lesion',labels)
                    label_name,native,data,val,lesion_path=next(x for x in candidates if x[0]==selected)
                    if val is None:
                        binary=data>0
                    else:
                        binary=data==val
                    lesion_image=nib.Nifti1Image(binary.astype(np.uint8),native.affine,native.header)
                    color=(255,0,0) if lesion_source.startswith('PROMIS') else (230,170,0)
                    lesion_id=f'{lesion_path.name}:component-{val}' if val is not None else lesion_path.name
                    masks.append((f'{lesion_source}: {label_name}',lesion_image,color,None,lesion_id,'lesion'))
            else:
                st.warning('No PROMIS or Clara lesion masks are available for this scan.')
        else:
            pid=st.text_input('Patient ID (exact CSV identifier)'); f=st.file_uploader('MRI sequence (.nii or .nii.gz)',type=['nii','gz']); m=st.file_uploader('Integer lesion mask (.nii or .nii.gz)',type=['nii','gz']); g=st.file_uploader('Optional gland mask',type=['nii','gz'])
            if not f or not m:return
            im=nifti(f); native=nifti(m); masks=[]
            zone_native=None
            if g:masks.append(('Prostate gland',nifti(g),(0,100,255),None,'','gland'))
            vals=np.unique(native.get_fdata());
            if not np.all(np.isfinite(vals)) or not np.all(vals==np.floor(vals)):raise ValueError('Mask must contain integer labels.')
            for i,val in enumerate(vals[vals>0]):
                lid=st.text_input(f'CSV lesion ID for mask label {int(val)}',str(int(val)),key=f'lid{val}')
                masks.append((f'Lesion {lid}',native,[(255,0,0),(230,170,0),(0,200,0)][i%3],val,lid,'lesion'))
        a=im.get_fdata(dtype=np.float32); layers=[]; initial=np.zeros(a.shape,bool)
        for name,native,color,val,lid,kind in masks:
            if not st.checkbox(name,True,key='mask_'+name):continue
            b=native.get_fdata(); binary=nib.Nifti1Image((b>0 if val is None else b==val).astype(np.uint8),native.affine)
            aligned=resample_from_to(binary,im,order=0).get_fdata()>0
            detail='Anatomical gland mask' if kind=='gland' else 'No matched pathology available'
            if kind=='lesion':
                if zones is not None:
                    detail=patient_summary(zones,pid) or detail
                if pathology is not None:
                    match=pathology[pathology.patient_id==pid]
                    target=str(lid).split(':component-',1)[0]
                    by_path=match.lesion_mask_path.astype(str).str.replace('\\','/',regex=False).str.split('/').str[-1]==target
                    by_id=match.lesion_id.astype(str)==str(lid)
                    match=match[by_path|by_id]
                    if len(match)==1:
                        r=match.iloc[0]; detail=f"{r.get('report','')} | Gleason: {r.get('gleason','') or 'not available'}"
                detail+=' | '+volume(native,val)
                initial |= aligned
            layers.append((aligned,name,color,detail,'outline' if kind=='gland' else 'fill'))
        if zone_native is not None and st.checkbox('20-core SBx sectors',False,key='mask_sbx_sectors'):
            zone_values=np.asanyarray(zone_native.dataobj)
            aligned_zones=resample_from_to(zone_native,im,order=0).get_fdata().round().astype(np.uint8)
            present=[int(z) for z in np.unique(zone_values) if 1<=z<=20]
            for zone_id in present:
                layers.append((aligned_zones==zone_id,f'SBx sector {zone_id}',(0,220,220),
                               sector_detail(zones,pid,zone_id),'dotted'))
        local_stack(a,layers,int(np.argmax(initial.sum(axis=(0,1)))) if initial.any() else a.shape[2]//2)
        for _,name,_,detail,_ in layers:
            if name!='Prostate gland':st.write(name+': '+detail)
    except Exception as e:st.error(f'Unable to load MRI: {e}')

def viewer(pathology=None,zones=None,radiology=None):
    """Data-driven synchronized T2W/DWI/ADC viewer with shared overlay toggles."""
    from integration import patient_summary
    from scipy.ndimage import label as component_labels

    st.subheader('Interactive MRI and pathology')
    st.caption('T2W, DWI and ADC are displayed side by side. Scroll or drag to move all three sequences together.')
    imaging_source=st.radio('Imaging source',['Dataset scan','Upload images'],horizontal=True)
    if imaging_source=='Upload images':
        from upload_viewer import uploaded_viewer
        uploaded_viewer();return
    if radiology is None or radiology.empty:
        st.warning('No radiology records are available.'); return
    if not {'patientID','scandate'}<=set(radiology):
        st.error('Radiology data must contain patientID and scandate columns.'); return

    app_root=Path(__file__).parent
    patients=sorted(x for x in radiology.patientID.astype(str).unique() if x)
    if zones is not None and not zones.empty and {'patient_id','samtaken'}<=set(zones):
        sampled_ids=set(zones.loc[pd.to_numeric(zones.samtaken,errors='coerce')==1,'patient_id'].astype(str))
        patients=[patient for patient in patients if patient in sampled_ids]
    if not patients:
        st.warning('No patients are available in the radiology data.'); return
    select_patient,select_scan=st.columns(2)
    with select_patient: pid=st.selectbox('Patient ID',patients)
    patient_rows=radiology[radiology.patientID.astype(str)==pid]
    dates=sorted(x for x in patient_rows.scandate.astype(str).unique() if x)
    with select_scan: scan_date=st.selectbox('Scan date',dates)
    rows=patient_rows[patient_rows.scandate.astype(str)==scan_date]

    selection=(pid,scan_date)
    if st.button('Load selected scan',type='primary',key='load_selected_scan'):
        st.session_state['loaded_viewer_selection']=selection
    if st.session_state.get('loaded_viewer_selection')!=selection:
        st.info('Select a patient and scan date, then press Load selected scan.')
        return

    loading_notice=st.info(f'Preparing synchronized MRI viewer for {pid}. The first load caches this case locally…')
    try:
        with st.spinner(f'Preparing synchronized MRI viewer for {pid}…'):
            sequence_paths={}
            for column,name in [('t2_path','T2W'),('dwi_path','DWI'),('adc_path','ADC')]:
                paths=scan_paths(rows,column,app_root,pid)
                if not paths: st.warning(f'No {name} path is available for this scan.'); return
                if not paths[0].is_file(): st.warning(f'{name} file was not found: {paths[0]}'); return
                sequence_paths[name]=paths[0]

        existing=scan_paths(rows,'existing_lesion_paths',app_root,pid)
        clara=scan_paths(rows,'clara_lesion_path',app_root,pid)
        glands=scan_paths(rows,'gland_path',app_root,pid)
        zone_paths=scan_paths(rows,'wp_cores_path',app_root,pid)
        default_zone_path=patient_mri_file(app_root,pid,'wp_map.nii.gz')
        if not zone_paths and default_zone_path.is_file(): zone_paths=[default_zone_path]
        prepared=prepared_case(file_token(sequence_paths['T2W']),file_token(sequence_paths['DWI']),
                               file_token(sequence_paths['ADC']),file_token(glands[0]) if glands else None,
                               tuple(file_token(path) for path in existing if path.is_file()),
                               tuple(file_token(path) for path in clara if path.is_file()),
                               file_token(zone_paths[0]) if zone_paths and zone_paths[0].is_file() else None)
        images=prepared['images'];promis_masks=prepared['promis'];clara_masks=prepared['clara']
        if not promis_masks:
            st.warning('No existing PROMIS lesions are available for this scan.')

        toggles=st.columns(4)
        with toggles[0]: show_gland=st.toggle('Prostate gland',value=True)
        with toggles[1]:
            show_promis=st.toggle('PROMIS lesions',value=True) if promis_masks else False
            if not promis_masks: st.caption('No PROMIS lesions')
        with toggles[2]:
            show_clara=st.toggle('Clara lesions',value=True) if clara_masks else False
            if not clara_masks: st.caption('No Clara lesions')
        with toggles[3]: show_sbx=st.toggle('20-core systematic biopsy',value=False)

        layers=[]; initial=np.zeros(images['T2W'].shape,bool); aligned_gland=prepared['gland']
        if show_gland and aligned_gland is not None:
            layers.append((aligned_gland,'Prostate gland',(255,128,0),'Anatomical gland mask','outline','gland'))

        aligned_zones=prepared['zones']
        if show_sbx:
            if aligned_zones is None:
                st.warning('The 20-core systematic-biopsy overlay requires a gland or sector mask.')
            else:
                for zone_id in sorted(int(x) for x in np.unique(aligned_zones) if 1<=x<=20):
                    layers.append((aligned_zones==zone_id,f'SBx sector {zone_id}',(0,220,220),
                                   sector_detail(zones,pid,zone_id),'dotted','sector'))

        def lesion_detail(path,native_volume,component=None):
            detail='Pathology unavailable'
            if pathology is not None and not pathology.empty and 'patient_id' in pathology:
                match=pathology[pathology.patient_id.astype(str)==pid]
                if 'lesion_mask_path' in match:
                    target=path.name
                    match=match[match.lesion_mask_path.astype(str).str.replace('\\','/',regex=False).str.split('/').str[-1]==target]
                if len(match)==1:
                    record=match.iloc[0]
                    detail=_record_pathology_label(record)
            if component is None: return detail+f' | Segmentation volume: {native_volume:.1f} mm³ ({native_volume/1000:.3f} mL)'
            return detail+f" | Component volume: {component.sum()*prepared['voxel_volume']:.1f} mm³"

        def center_sbx_detail(component):
            """Assign a Clara component to the SBx sector containing its center."""
            if aligned_zones is None:
                return 'Center SBx pathology: unavailable (no sector map)'
            coordinates=np.argwhere(component)
            if not len(coordinates):
                return 'Center SBx pathology: unavailable (empty lesion)'
            centroid=coordinates.mean(axis=0)
            center=coordinates[np.argmin(np.sum((coordinates-centroid)**2,axis=1))]
            zone_id=int(aligned_zones[tuple(center)])
            if not 1<=zone_id<=20:
                return 'Center SBx pathology: unavailable (center outside mapped sectors)'
            pathology_label=sector_detail(zones,pid,zone_id)
            return f'Center SBx sector {zone_id}: {SECTOR_NAMES[zone_id]} | Center SBx pathology: {pathology_label}'

        if show_clara:
            for path_text,binary,native_volume in clara_masks:
                path=Path(path_text)
                components,count=component_labels(binary,structure=np.ones((3,3,3),dtype=np.uint8))
                for component in range(1,count+1):
                    mask=components==component; initial|=mask
                    component_volume=mask.sum()*prepared['voxel_volume']
                    detail=center_sbx_detail(mask)+f' | Component volume: {component_volume:.1f} mm³'
                    layers.append((mask,f'Clara lesion {component}',(255,200,0),
                                   detail,'fill','lesion'))

        if show_promis:
            for number,(path_text,mask,native_volume) in enumerate(promis_masks,1):
                path=Path(path_text)
                initial|=mask
                layers.append((mask,f'PROMIS lesion {number}',(255,45,45),
                               lesion_detail(path,native_volume),'fill','lesion'))

        initial_slice=int(np.argmax(initial.sum(axis=(0,1)))) if initial.any() else images['T2W'].shape[2]//2
        synchronized_stack(images,layers,initial_slice)
        loading_notice.empty()
        if show_sbx and aligned_zones is not None:
            st.markdown('#### Systematic biopsy sectors')
            st.dataframe(sector_table(zones,pid),hide_index=True,use_container_width=True)
    except Exception as exc:
        st.error(f'Unable to load MRI: {exc}')
