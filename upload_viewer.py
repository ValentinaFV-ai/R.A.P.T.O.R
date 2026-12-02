"""Automatic NIfTI/DICOM upload router for the imaging UI."""

from pathlib import Path
import hashlib
import io
import tempfile
import zipfile

import nibabel as nib
import numpy as np
import streamlit as st
from nibabel.processing import resample_from_to


def _kind(upload):
    name=upload.name.lower()
    if name.endswith(('.nii','.nii.gz')): return 'nifti'
    if name.endswith('.zip'): return 'dicom'
    if name.endswith(('.dcm','.dicom')): return 'dicom'
    data=upload.getvalue()[:132]
    return 'dicom' if len(data)>=132 and data[128:132]==b'DICM' else 'unknown'


def _nifti(upload):
    from viewer import nifti
    return nifti(upload)


def _dicom_folder(uploads):
    digest=hashlib.sha256()
    for upload in uploads:digest.update(upload.name.encode());digest.update(upload.getvalue())
    folder=Path(tempfile.gettempdir())/'raptor-dicom-uploads'/digest.hexdigest()
    marker=folder/'.complete'
    if marker.is_file(): return folder
    folder.mkdir(parents=True,exist_ok=True)
    for upload in uploads:
        if upload.name.lower().endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(upload.getvalue())) as archive:
                for member in archive.infolist():
                    if member.is_dir():continue
                    name=Path(member.filename).name
                    if not name or name.startswith('.'):continue
                    (folder/name).write_bytes(archive.read(member))
        else:
            (folder/Path(upload.name).name).write_bytes(upload.getvalue())
    marker.touch();return folder


def uploaded_viewer():
    uploads=st.file_uploader('Upload MRI volume or DICOM series',
                             type=['nii','gz','dcm','dicom','zip'],accept_multiple_files=True)
    if not uploads:return
    kinds={_kind(upload) for upload in uploads}
    if 'unknown' in kinds or len(kinds)!=1:
        st.error('Upload either one to three NIfTI volumes or one DICOM series; do not mix formats.')
        return
    kind=next(iter(kinds));st.caption(f'Detected format: {"DICOM" if kind=="dicom" else "NIfTI"}')
    if kind=='dicom':
        from dicom_viewer import pacs_viewer
        pacs_viewer(_dicom_folder(uploads))
        return
    if len(uploads)>3:
        st.error('The synchronized NIfTI viewer accepts at most three volumes.');return
    volumes=[(Path(upload.name).name,_nifti(upload)) for upload in uploads]
    target=volumes[0][1];images={}
    for name,image in volumes:
        if image.shape==target.shape and np.allclose(image.affine,target.affine,rtol=0,atol=1e-4):
            data=image.get_fdata(dtype=np.float32)
        else:data=resample_from_to(image,target,order=1).get_fdata(dtype=np.float32)
        images[name]=data
    mask_uploads=st.file_uploader('Optional NIfTI lesion overlays',type=['nii','gz'],accept_multiple_files=True)
    layers=[]
    for number,mask_upload in enumerate(mask_uploads or [],1):
        native=_nifti(mask_upload);mask=resample_from_to(native,target,order=0).get_fdata()>0
        if mask.any():
            color=(255,45,45) if number%2 else (255,200,0)
            layers.append((mask,f'Lesion {number}',color,'Uploaded lesion mask','fill','lesion'))
    initial=int(np.argmax(np.logical_or.reduce([layer[0] for layer in layers]).sum(axis=(0,1)))) if layers else target.shape[2]//2
    if len(images)==1:
        from viewer import local_stack
        legacy_layers=[(mask,label,color,detail,style) for mask,label,color,detail,style,_ in layers]
        local_stack(next(iter(images.values())),legacy_layers,initial)
    else:
        while len(images)<3:
            name,data=next(reversed(images.items()));images[name+' (copy)']=data
        from viewer import synchronized_stack
        synchronized_stack(images,layers,initial,names=list(images))
