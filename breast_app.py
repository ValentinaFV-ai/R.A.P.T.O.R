"""Lightweight first-30 Duke Breast Cancer MRI demo shell."""

from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from breast_matching import match_duke_lesions


FIRST_N = 30
REQUIRED = {"patient_id", "precontrast_path", "postcontrast_path"}


def _read_optional(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.is_file() else None


def _first_thirty(frame):
    ids = list(dict.fromkeys(frame.patient_id.astype(str)))[:FIRST_N]
    return frame[frame.patient_id.astype(str).isin(ids)].copy(), ids


def breast_demo(app_root):
    st.header('Duke Breast Cancer MRI — first 30 cases')
    st.caption('Public research dataset · DCE-MRI and radiologist lesion annotations · not for clinical use')

    app_root = Path(app_root)
    data_root = Path(os.environ.get('RAPTOR_BREAST_ROOT', app_root / 'data' / 'duke_breast_first30'))
    manifest_path = data_root / 'duke_breast_first30_radiology.csv'
    clinical_path = data_root / 'duke_breast_first30_pathology.csv'

    manifest = _read_optional(manifest_path)
    if manifest is None:
        st.info('The breast-demo shell is ready, but the first-30 data package has not been prepared yet.')
        st.markdown('[Open the official Duke Breast Cancer MRI collection](https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/)')
        st.write('Expected folder:', str(data_root))
        st.code(
            'duke_breast_first30/\n'
            '  duke_breast_first30_radiology.csv\n'
            '  duke_breast_first30_pathology.csv\n'
            '  <patient_id>/precontrast.nii.gz\n'
            '  <patient_id>/postcontrast_1.nii.gz\n'
            '  <patient_id>/subtraction.nii.gz\n'
            '  <patient_id>/lesion_mask.nii.gz'
        )
        st.warning('Only 30 unique patient IDs will be accepted; the application will not load the full Duke collection.')
        return

    missing = REQUIRED - set(manifest)
    if missing:
        st.error('Breast manifest is missing: ' + ', '.join(sorted(missing)))
        return
    manifest, patient_ids = _first_thirty(manifest)
    clinical = _read_optional(clinical_path)
    annotation_columns=['patient_id','lesion_id','row_start','row_end','column_start',
                        'column_end','slice_start','slice_end','pathology_lesion_id']
    present=[column for column in annotation_columns if column in manifest]
    annotations=manifest[present].copy() if {'patient_id','lesion_id'}<=set(present) else None
    if clinical is not None and 'patient_id' in clinical:
        clinical = clinical[clinical.patient_id.astype(str).isin(patient_ids)].copy()
    if annotations is not None and 'patient_id' in annotations:
        annotations = annotations[annotations.patient_id.astype(str).isin(patient_ids)].copy()

    st.subheader('Lesion–pathology matching')
    can_match=clinical is not None and annotations is not None and not clinical.empty and not annotations.empty
    if st.button('Run Duke lesion–pathology matching',type='primary',disabled=not can_match):
        try:
            st.session_state['duke_matching']=match_duke_lesions(annotations,clinical)
            st.success(f"Matched {len(st.session_state['duke_matching'])} radiologist lesion records.")
        except Exception as error:st.error(f'Duke matching could not complete: {error}')
    matched=st.session_state.get('duke_matching')
    if matched is None and can_match:
        try:
            matched=match_duke_lesions(annotations,clinical)
            st.session_state['duke_matching']=matched
        except Exception as error:
            st.warning(f'Pathology hover linkage is unavailable: {error}')
    if matched is not None:
        st.dataframe(matched,hide_index=True,use_container_width=True)
        st.download_button('Download Duke lesion-level matches',matched.to_csv(index=False),
                           'duke_first30_lesion_pathology_matches.csv',mime='text/csv')
    elif not can_match:
        st.info('Add the first-30 clinical/pathology and annotation CSVs to enable matching.')

    metric_cases,metric_annotations,metric_sequences=st.columns(3)
    metric_cases.metric('Patients',len(patient_ids))
    metric_annotations.metric('Annotated lesions',0 if annotations is None else len(annotations))
    available=(manifest.precontrast_path.astype(str).str.strip().ne('') &
               manifest.postcontrast_path.astype(str).str.strip().ne('')).sum()
    metric_sequences.metric('Cases with required DCE series',int(available))

    if clinical is not None:
        charts=[]
        for label,candidates in [
            ('Molecular subtype',['molecular_subtype','Molecular Subtype']),
            ('Nottingham grade',['nottingham_grade','Nottingham grade']),
            ('ER status',['er_status','ER status']),
        ]:
            column=next((name for name in candidates if name in clinical),None)
            if column:
                counts=clinical[column].replace('',pd.NA).dropna().value_counts().rename_axis(label).reset_index(name='Number')
                if not counts.empty: charts.append((label,counts))
        if charts:
            panels=st.columns(min(3,len(charts)))
            for panel,(label,counts) in zip(panels,charts):
                with panel:
                    st.plotly_chart(px.bar(counts,x=label,y='Number',text='Number'),
                                    use_container_width=True,config={'displayModeBar':False})

    patient_id=st.selectbox('Patient ID',patient_ids)
    patient_rows=manifest[manifest.patient_id.astype(str)==patient_id]
    row=patient_rows.iloc[0]
    if annotations is not None:
        patient_annotations=annotations[annotations.patient_id.astype(str)==patient_id]
        if patient_annotations.empty: st.warning('No lesion annotation is available for this patient.')
    else: patient_annotations=pd.DataFrame()
    patient_matches=(matched[matched.patient_id.astype(str)==patient_id]
                     if matched is not None and not matched.empty else pd.DataFrame())

    def pathology_detail(annotation):
        if patient_matches.empty:
            return 'Associated pathology unavailable'
        lesion_id=str(annotation.get('lesion_id',''))
        rows=patient_matches[patient_matches.lesion_id.astype(str)==lesion_id]
        if len(rows)!=1:
            return 'Associated pathology unavailable'
        result=rows.iloc[0]
        status=str(result.get('link_status','')).strip()
        if not status.startswith('matched'):
            return f'Associated pathology unavailable · {status or "unmatched"}'
        fields=[
            ('Histology',result.get('histologic_type','')),
            ('Nottingham grade',result.get('nottingham_grade','')),
            ('ER',result.get('er_status','')),
            ('PR',result.get('pr_status','')),
            ('HER2',result.get('her2_status','')),
            ('Molecular subtype',result.get('molecular_subtype','')),
            ('Tumor side',result.get('tumor_side','')),
        ]
        details=[f'{label}: {str(value).strip()}' for label,value in fields if str(value).strip()]
        details.append(f'Linkage: {status}')
        return ' | '.join(details)

    def resolve(value):
        path=Path(str(value))
        if not path.is_absolute(): path=data_root/path
        return path
    sequence_columns=[('Pre-contrast','precontrast_path','precontrast'),
                      ('First post-contrast','postcontrast_path','postcontrast_1'),
                      ('Subtraction','subtraction_path','subtraction')]
    available_sequences=[]
    for label,column,folder_name in sequence_columns:
        listed=resolve(row[column]) if column in row and str(row[column]).strip() else None
        fallback=data_root/patient_id/folder_name
        candidates=[path for path in (listed,fallback) if path is not None]
        path=next((candidate for candidate in candidates if candidate.exists()),None)
        if path is not None and path not in [item[1] for item in available_sequences]:
            available_sequences.append((label,path))
    if not available_sequences:
        st.warning(f'No prepared image paths are available for {patient_id}. Checked {data_root/patient_id}.');return
    if st.button('Load selected breast scan',type='primary'):
        st.session_state['loaded_breast_patient']=patient_id
    if st.session_state.get('loaded_breast_patient')!=patient_id:
        st.info('Press Load selected breast scan to initialize the viewer.');return

    from dicom_viewer import image_format,pacs_viewer,load_dicom_series,dicom_geometry_matches,stage_dicom_series
    formats={image_format(path) for _,path in available_sequences}
    if formats <= {'dicom','dicom-series'}:
        def load_sequence(item):
            label,path=item
            folder=path if path.is_dir() else path.parent
            folder=stage_dicom_series(folder,patient_id)
            volume,metadata=load_dicom_series(folder)
            return label,path,volume,metadata
        with st.spinner('Loading pre- and post-contrast DICOM series…'):
            with ThreadPoolExecutor(max_workers=2) as executor:
                loaded=list(executor.map(load_sequence,available_sequences[:2]))
        target_volume=loaded[0][2]
        overlays=[];initial_slices=[]
        required_box={'row_start','row_end','column_start','column_end','slice_start','slice_end'}
        if not patient_annotations.empty and required_box<=set(patient_annotations):
            for number,(_,annotation) in enumerate(patient_annotations.iterrows(),1):
                mask=np.zeros(target_volume.shape,dtype=bool)
                values={name:int(float(annotation[name])) for name in required_box}
                r0=max(0,values['row_start']);r1=min(target_volume.shape[0],values['row_end']+1)
                c0=max(0,values['column_start']);c1=min(target_volume.shape[1],values['column_end']+1)
                z0=max(0,values['slice_start']-1);z1=min(target_volume.shape[2],values['slice_end'])
                mask[r0:r1,c0:c1,z0:z1]=True
                if z1>z0: initial_slices.append((z0+z1-1)//2)
                detail=pathology_detail(annotation)
                overlays.append((mask,f'Radiologist lesion {number}',(255,45,45),detail,'outline','lesion'))
        initial=initial_slices[0] if initial_slices else target_volume.shape[2]//2
        if len(loaded)>=2:
            if not dicom_geometry_matches(loaded[0][3],loaded[1][3]):
                st.error('Precontrast and first-postcontrast DICOM series do not share the same physical grid; synchronized display was not attempted.')
                return
            from viewer import synchronized_stack
            images={label:volume for label,_,volume,_ in loaded}
            full_stack=st.toggle('Load every DICOM slice (slower)',value=False,
                                 help='Fast mode displays every second slice; enable this for the complete 160-slice stack.')
            slice_step=1 if full_stack else max(1,int(np.ceil(target_volume.shape[2]/80)))
            if slice_step>1: st.caption(f'Fast DICOM mode: displaying {len(range(0,target_volume.shape[2],slice_step))} representative slices. Enable the full stack above when needed.')
            synchronized_stack(images,overlays,initial,names=list(images),slice_step=slice_step,max_panel_width=320)
        else:
            label,path,_,_=loaded[0]
            st.info('Only one DICOM series is prepared for this patient; the synchronized view will appear after the second series is extracted.')
            pacs_viewer(path if path.is_dir() else path.parent,overlays=overlays,initial=initial)
    elif formats=={'nifti'} and len(available_sequences)>=3:
        import nibabel as nib
        from nibabel.processing import resample_from_to
        from viewer import synchronized_stack
        loaded=[]
        for label,path in available_sequences[:3]: loaded.append((label,nib.as_closest_canonical(nib.load(path))))
        target=loaded[0][1]
        images={label:(image.get_fdata(dtype=np.float32) if image.shape==target.shape and
                       np.allclose(image.affine,target.affine,rtol=0,atol=1e-4)
                       else resample_from_to(image,target,order=1).get_fdata(dtype=np.float32))
                for label,image in loaded}
        layers=[]
        lesion_value=str(row.get('lesion_path','')).strip()
        if lesion_value:
            lesion=nib.as_closest_canonical(nib.load(resolve(lesion_value)))
            mask=resample_from_to(lesion,target,order=0).get_fdata()>0
            if mask.any(): layers.append((mask,'Radiologist lesion',(255,45,45),'Radiologist annotation','outline','lesion'))
        initial=int(np.argmax(layers[0][0].sum(axis=(0,1)))) if layers else target.shape[2]//2
        synchronized_stack(images,layers,initial,names=list(images))
    else:
        st.error('The selected case mixes unsupported formats. Use three NIfTI volumes or one DICOM series at a time.')
