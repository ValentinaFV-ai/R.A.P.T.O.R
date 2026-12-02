"""Lesion-level Duke MRI annotation to pathology linkage."""

import re
import pandas as pd


PATHOLOGY_FIELDS={
    'er_status':['er_status','estrogen_receptor_status'],
    'pr_status':['pr_status','progesterone_receptor_status'],
    'her2_status':['her2_status','human_epidermal_growth_factor_2_receptor_status'],
    'molecular_subtype':['molecular_subtype'],
    'nottingham_grade':['nottingham_grade'],
    'histologic_type':['histologic_type','histology'],
    'tumor_side':['tumor_side','side_of_cancer','side_annotated'],
}

PATHOLOGY_TERMS=('patholog','receptor','erstatus','prstatus','her2','molecularsubtype',
                 'nottingham','histolog','tumorgrade','oncotype','tnm','biopsy')


def _normalized(value):
    return re.sub(r'[^a-z0-9]','',str(value).lower())


def _find_column(frame,aliases):
    lookup={_normalized(column):column for column in frame.columns}
    for alias in aliases:
        key=_normalized(alias)
        if key in lookup:return lookup[key]
    for alias in aliases:
        key=_normalized(alias)
        for normalized,column in lookup.items():
            if key and key in normalized:return column
    return None


def split_combined_datasheet(combined):
    """Split a combined lesion table, retaining explicit keys in both outputs."""
    if combined is None or combined.empty:raise ValueError('Combined breast datasheet is empty')
    if 'patient_id' not in combined:raise ValueError('Combined breast datasheet requires patient_id')
    data=combined.copy()
    if 'lesion_id' not in data:
        data['lesion_id']=data.groupby(data.patient_id.astype(str)).cumcount().add(1).map(lambda n:f'radiologist-lesion-{n}')
    keys=['patient_id','lesion_id']
    pathology_columns=[]
    for column in data.columns:
        normalized=_normalized(column)
        if column not in keys and any(term in normalized for term in PATHOLOGY_TERMS):
            pathology_columns.append(column)
    radiology_columns=[column for column in data.columns if column not in pathology_columns]
    radiology=data[radiology_columns].copy()
    pathology=data[keys+pathology_columns].copy().drop_duplicates()
    pathology['pathology_lesion_id']=pathology['lesion_id']
    return radiology,pathology


def match_duke_lesions(annotations,clinical):
    """Link curated Duke MRI lesions to the biopsied-tumor pathology row."""
    if annotations is None or annotations.empty:raise ValueError('Duke lesion annotations are required')
    if clinical is None or clinical.empty:raise ValueError('Duke clinical/pathology data are required')
    if 'patient_id' not in annotations or 'patient_id' not in clinical:
        raise ValueError('Both Duke tables require patient_id')
    lesions=annotations.copy().reset_index(drop=True)
    if 'lesion_id' not in lesions:
        lesions['lesion_id']=lesions.groupby(lesions.patient_id.astype(str)).cumcount().add(1).map(lambda n:f'radiologist-lesion-{n}')
    field_columns={output:_find_column(clinical,aliases) for output,aliases in PATHOLOGY_FIELDS.items()}
    rows=[]
    for _,lesion in lesions.iterrows():
        patient_id=str(lesion['patient_id']);candidates=clinical[clinical.patient_id.astype(str)==patient_id]
        selected=None;status='missing pathology record'
        if len(candidates)==1:
            selected=candidates.iloc[0];status='matched curated biopsied lesion by patient ID'
        elif len(candidates)>1 and 'pathology_lesion_id' in candidates:
            lesion_key=lesion.get('pathology_lesion_id',lesion['lesion_id'])
            exact=candidates[candidates.pathology_lesion_id.astype(str)==str(lesion_key)]
            if len(exact)==1:selected=exact.iloc[0];status='matched by patient and pathology lesion ID'
            else:status='ambiguous pathology lesion records'
        elif len(candidates)>1:status='ambiguous pathology records'
        output={'patient_id':patient_id,'lesion_id':str(lesion['lesion_id']),'link_status':status}
        for coordinate in ['row_start','row_end','column_start','column_end','slice_start','slice_end']:
            output[coordinate]=lesion.get(coordinate,'')
        for field,column in field_columns.items():output[field]=selected.get(column,'') if selected is not None and column else ''
        rows.append(output)
    return pd.DataFrame(rows)
