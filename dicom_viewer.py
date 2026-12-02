"""Small PACS-style DICOM series viewer with optional lesion overlays."""

from pathlib import Path
import base64
import hashlib
import io
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image


def image_format(path):
    """Return nifti, dicom, dicom-series, zip, or unknown from content/path."""
    path=Path(path)
    name=path.name.lower()
    if path.is_dir(): return 'dicom-series'
    if name.endswith(('.nii','.nii.gz')): return 'nifti'
    if name.endswith('.zip'): return 'zip'
    if name.endswith(('.dcm','.dicom')): return 'dicom'
    try:
        with path.open('rb') as stream:
            header=stream.read(132)
        if len(header)>=132 and header[128:132]==b'DICM': return 'dicom'
    except OSError: pass
    return 'unknown'


@lru_cache(maxsize=24)
def _series_files_cached(folder_text):
    folder=Path(folder_text)
    files=[]
    for path in folder.rglob('*'):
        if path.is_file() and not path.name.startswith('.'):
            files.append(path)
    return tuple(str(path) for path in sorted(files))


def _series_files(folder):
    return tuple(Path(path) for path in _series_files_cached(str(Path(folder).resolve())))


def _signature(folder):
    return tuple(str(path) for path in _series_files(folder))


def stage_dicom_series(folder,patient_id='case'):
    """Copy one Drive-hosted series to Colab local disk using parallel reads."""
    source=Path(folder).resolve()
    cache_root=os.environ.get('RAPTOR_LOCAL_DICOM_CACHE')
    if not cache_root:
        return source
    cache_root=Path(cache_root).expanduser().resolve()
    try:
        source.relative_to(cache_root)
        return source
    except ValueError:
        pass
    key=hashlib.sha256(str(source).encode()).hexdigest()[:10]
    destination=cache_root/str(patient_id)/f'{source.name}-{key}'
    marker=destination/'.ready'
    if marker.is_file():
        return destination
    files=_series_files(source)
    if not files:
        return source
    destination.mkdir(parents=True,exist_ok=True)
    def copy(path):
        target=destination/path.relative_to(source)
        if not target.is_file() or target.stat().st_size!=path.stat().st_size:
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_name(target.name+'.partial')
            shutil.copyfile(path,temporary)
            os.replace(temporary,target)
    with ThreadPoolExecutor(max_workers=min(8,len(files))) as executor:
        tuple(executor.map(copy,files))
    marker.write_text(str(source))
    return destination


@st.cache_resource(show_spinner=False,max_entries=3)
def _load_series(signature):
    import pydicom
    def read(filename):
        try:
            dataset=pydicom.dcmread(filename)
            if hasattr(dataset,'PixelData') and int(getattr(dataset,'Rows',0))>0:
                return dataset
        except Exception:
            return None
        return None
    with ThreadPoolExecutor(max_workers=min(8,len(signature))) as executor:
        datasets=[dataset for dataset in executor.map(read,signature) if dataset is not None]
    if not datasets: raise ValueError('No readable image DICOM instances were found.')
    series={str(getattr(dataset,'SeriesInstanceUID','unknown')) for dataset in datasets}
    if len(series)>1: raise ValueError('The selected directory contains multiple DICOM series.')
    orientation=np.asarray(getattr(datasets[0],'ImageOrientationPatient',[1,0,0,0,1,0]),dtype=float)
    normal=np.cross(orientation[:3],orientation[3:])
    def position(dataset):
        ipp=getattr(dataset,'ImagePositionPatient',None)
        if ipp is not None: return float(np.dot(np.asarray(ipp,dtype=float),normal))
        return float(getattr(dataset,'InstanceNumber',0))
    datasets.sort(key=position)
    shape={(int(dataset.Rows),int(dataset.Columns)) for dataset in datasets}
    if len(shape)!=1: raise ValueError('DICOM instances do not share one image matrix.')
    def pixels(dataset):
        pixels=dataset.pixel_array.astype(np.float32)
        pixels=pixels*float(getattr(dataset,'RescaleSlope',1))+float(getattr(dataset,'RescaleIntercept',0))
        return pixels
    with ThreadPoolExecutor(max_workers=min(4,len(datasets))) as executor:
        frames=list(executor.map(pixels,datasets))
    volume=np.stack(frames,axis=-1)
    metadata={
        'Patient ID':str(getattr(datasets[0],'PatientID','')),
        'Study':str(getattr(datasets[0],'StudyDescription','')),
        'Series':str(getattr(datasets[0],'SeriesDescription','')),
        'Modality':str(getattr(datasets[0],'Modality','')),
        'Instances':len(datasets),
        '_geometry':{
            'shape':tuple(int(value) for value in volume.shape),
            'orientation':tuple(float(value) for value in orientation),
            'pixel_spacing':tuple(float(value) for value in getattr(datasets[0],'PixelSpacing',[1,1])),
            'positions':tuple(float(position(dataset)) for dataset in datasets),
        },
    }
    return volume,metadata


def load_dicom_series(folder):
    return _load_series(_signature(folder))


def dicom_geometry_matches(first,second,atol=1e-3):
    """Return True when two DICOM volumes occupy the same ordered image grid."""
    left=first.get('_geometry',{});right=second.get('_geometry',{})
    if left.get('shape')!=right.get('shape'): return False
    for key in ('orientation','pixel_spacing','positions'):
        a=np.asarray(left.get(key,()),dtype=float);b=np.asarray(right.get(key,()),dtype=float)
        if a.shape!=b.shape or not np.allclose(a,b,rtol=0,atol=atol): return False
    return True


def pacs_viewer(folder,overlays=None,initial=None,height=720):
    """Render one DICOM series. Overlays use the prostate layer tuple contract."""
    volume,metadata=load_dicom_series(folder)
    overlays=overlays or []
    if initial is None: initial=volume.shape[2]//2
    finite=volume[np.isfinite(volume)]
    low,high=np.percentile(finite,[1,99]) if finite.size else (0,1)
    scaled=np.nan_to_num(np.clip((volume-low)/max(high-low,1e-6),0,1)*255).astype(np.uint8)
    frames=[]
    for index in range(volume.shape[2]):
        base=scaled[:,:,index]
        base_buffer=io.BytesIO();Image.fromarray(base).save(base_buffer,format='JPEG',quality=82)
        rgba=np.zeros((*base.shape,4),dtype=np.uint8)
        hit=np.zeros(base.shape,dtype=np.uint8)
        for layer_number,(mask,label,color,detail,style,kind) in enumerate(overlays,1):
            if mask.shape!=volume.shape: continue
            layer=mask[:,:,index].astype(bool)
            if not layer.any(): continue
            hit[layer]=min(layer_number,255)
            from scipy.ndimage import binary_erosion
            edge=layer & ~binary_erosion(layer)
            if style=='fill':
                rgba[layer,:3]=color;rgba[layer,3]=90
                rgba[edge,:3]=color;rgba[edge,3]=255
            else:
                rgba[edge,:3]=color;rgba[edge,3]=255
        overlay_buffer=io.BytesIO();Image.fromarray(rgba,'RGBA').save(overlay_buffer,format='PNG',compress_level=1)
        hit_buffer=io.BytesIO();Image.fromarray(hit,'L').save(hit_buffer,format='PNG',compress_level=1)
        frames.append([
            'data:image/jpeg;base64,'+base64.b64encode(base_buffer.getvalue()).decode(),
            'data:image/png;base64,'+base64.b64encode(overlay_buffer.getvalue()).decode(),
            'data:image/png;base64,'+base64.b64encode(hit_buffer.getvalue()).decode(),
        ])
    display_metadata={key:value for key,value in metadata.items() if not key.startswith('_')}
    payload=json.dumps({'frames':frames,'initial':int(initial),'metadata':display_metadata,
                        'layers':[[label,detail,list(color),kind]
                                  for _,label,color,detail,_,kind in overlays]}).replace('<','\\u003c')
    html="""
    <style>body{margin:0;background:#090d15;color:#e5e7eb;font:13px system-ui}.bar{display:flex;gap:8px;align-items:center;
    flex-wrap:wrap;padding:7px 9px;background:#151b27}.bar button,.bar label{border:1px solid #475467;border-radius:5px;background:#202938;
    color:#fff;padding:5px 9px}#stage{position:relative;overflow:hidden;height:590px}canvas{width:100%;height:100%;object-fit:contain;
    touch-action:none}input[type=range]{width:100%;accent-color:#36a269}#status{margin-left:auto}.meta{padding:5px 9px;color:#98a2b3}
    #tip{position:absolute;z-index:5;box-sizing:border-box;max-width:min(380px,90%);max-height:92%;overflow:auto;overflow-wrap:anywhere;
    background:#111827ed;color:white;border:1px solid #64748b;border-radius:8px;padding:12px;pointer-events:none;white-space:pre-wrap;box-shadow:0 4px 16px #0008}</style>
    <div class="bar"><button id="auto">Auto window</button><button id="reset">Reset view</button><button id="invert">Invert</button><label><input id="lesions" type="checkbox" checked> Lesions</label>
    <button id="full">Fullscreen</button><span id="status"></span></div><input id="slice" type="range"><div id="stage"><canvas id="view"></canvas><div id="tip" hidden></div></div>
    <div class="meta" id="meta"></div><script>const data="""+payload+""";const canvas=document.getElementById('view'),ctx=canvas.getContext('2d');
    const slider=document.getElementById('slice'),status=document.getElementById('status'),stage=document.getElementById('stage'),tip=document.getElementById('tip');
    const hitCanvas=document.createElement('canvas'),hc=hitCanvas.getContext('2d',{willReadFrequently:true});let i=data.initial,zoom=1,panX=0,panY=0,
    brightness=0,contrast=1,inverted=false,drag=null,frames=[];document.getElementById('meta').textContent=Object.entries(data.metadata).map(x=>x[0]+': '+x[1]).join('  |  ');
    function load(src){return new Promise((ok,bad)=>{const im=new Image();im.onload=()=>ok(im);im.onerror=bad;im.src=src})}function draw(){if(!frames.length)return;
    tip.hidden=true;const base=frames[i][0],overlay=frames[i][1],hitImage=frames[i][2];canvas.width=hitCanvas.width=stage.clientWidth*devicePixelRatio;canvas.height=hitCanvas.height=stage.clientHeight*devicePixelRatio;
    ctx.save();hc.save();ctx.clearRect(0,0,canvas.width,canvas.height);hc.clearRect(0,0,hitCanvas.width,hitCanvas.height);
    ctx.translate(canvas.width/2+panX,canvas.height/2+panY);hc.translate(hitCanvas.width/2+panX,hitCanvas.height/2+panY);ctx.scale(zoom,zoom);hc.scale(zoom,zoom);
    const s=Math.min(canvas.width/base.width,canvas.height/base.height),w=base.width*s,h=base.height*s;
    ctx.filter='brightness('+(100+brightness)+'%) contrast('+(contrast*100)+'%)'+(inverted?' invert(1)':'');ctx.drawImage(base,-w/2,-h/2,w,h);ctx.filter='none';
    if(document.getElementById('lesions').checked){ctx.drawImage(overlay,-w/2,-h/2,w,h);hc.drawImage(hitImage,-w/2,-h/2,w,h)}ctx.restore();hc.restore();slider.value=i;status.textContent='Slice '+(i+1)+' / '+frames.length+'  W/L '+Math.round(contrast*100)+'/'+Math.round(brightness)}
    Promise.all(data.frames.map(x=>Promise.all(x.map(load)))).then(x=>{frames=x;slider.min=0;slider.max=x.length-1;draw()});slider.oninput=()=>{i=+slider.value;draw()};
    canvas.onwheel=e=>{e.preventDefault();if(e.ctrlKey){zoom=Math.max(.3,Math.min(8,zoom*(e.deltaY>0?.9:1.1)))}else{i=Math.max(0,Math.min(frames.length-1,i+Math.sign(e.deltaY)))}draw()};
    canvas.oncontextmenu=e=>e.preventDefault();canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,b:e.button,px:panX,py:panY,br:brightness,c:contrast}};
    function inspect(e){if(!frames.length||!document.getElementById('lesions').checked){tip.hidden=true;return}let r=canvas.getBoundingClientRect();
      let x=Math.floor((e.clientX-r.left)*canvas.width/r.width),y=Math.floor((e.clientY-r.top)*canvas.height/r.height);
      if(x<0||y<0||x>=hitCanvas.width||y>=hitCanvas.height){tip.hidden=true;return}let layerNumber=hc.getImageData(x,y,1,1).data[0],layer=layerNumber?data.layers[layerNumber-1]:null;
      tip.hidden=!layer;if(layer){tip.textContent=layer[0]+'\\n'+layer[1].split(' | ').join('\\n');let sr=stage.getBoundingClientRect(),px=e.clientX-sr.left,py=e.clientY-sr.top;
        let left=px+14,top=py+14,w=tip.offsetWidth,h=tip.offsetHeight;if(left+w>sr.width-4)left=px-w-14;if(top+h>sr.height-4)top=py-h-14;
        tip.style.left=Math.max(4,Math.min(left,sr.width-w-4))+'px';tip.style.top=Math.max(4,Math.min(top,sr.height-h-4))+'px'}}
    canvas.onpointermove=e=>{if(!drag){inspect(e);return}const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(drag.b===2){panX=drag.px+dx*devicePixelRatio;panY=drag.py+dy*devicePixelRatio}
    else{brightness=Math.max(-100,Math.min(200,drag.br-dy));contrast=Math.max(.1,Math.min(5,drag.c+dx/150))}draw()};canvas.onpointerup=e=>{drag=null;inspect(e)};canvas.onpointerleave=()=>tip.hidden=true;
    function autoWindow(){brightness=0;contrast=1;inverted=false;draw()}function reset(){zoom=1;panX=panY=0;draw()}
    document.getElementById('auto').onclick=autoWindow;document.getElementById('reset').onclick=reset;canvas.ondblclick=reset;
    document.getElementById('invert').onclick=()=>{inverted=!inverted;draw()};document.getElementById('lesions').onchange=draw;document.getElementById('full').onclick=()=>stage.requestFullscreen();
    </script>"""
    components.html(html,height=height,scrolling=False)
