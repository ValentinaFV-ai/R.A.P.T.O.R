"""Create separated first-30 Duke radiology/pathology tables and a locked holdout audit."""

from pathlib import Path
import argparse
import json
import re

import pandas as pd


ER={0:'Negative',1:'Positive'}
HER2={0:'Negative',1:'Positive',2:'Borderline'}
SUBTYPE={0:'Luminal-like',1:'ER/PR positive, HER2 positive',2:'HER2',3:'Triple negative'}
NOTTINGHAM={1:'Low',2:'Intermediate',3:'High'}
HISTOLOGY={0:'DCIS',1:'Invasive ductal',2:'Invasive lobular',3:'Metaplastic',4:'LCIS',
           5:'Tubular',6:'Mixed',7:'Micropapillary',8:'Colloid',9:'Mucinous',10:'Medullary'}


def natural_id(value):
    match=re.search(r'(\d+)$',str(value))
    return int(match.group(1)) if match else 10**9


def decode(value,mapping):
    number=pd.to_numeric(value,errors='coerce')
    return mapping.get(int(number),'') if pd.notna(number) else ''


def prepare(annotation_xlsx,clinical_xlsx,output):
    boxes=pd.read_excel(annotation_xlsx).rename(columns={
        'Patient ID':'patient_id','Start Row':'row_start','End Row':'row_end',
        'Start Column':'column_start','End Column':'column_end',
        'Start Slice':'slice_start','End Slice':'slice_end'})
    boxes=boxes.sort_values('patient_id',key=lambda series:series.map(natural_id)).head(30).copy()
    boxes['patient_id']=boxes.patient_id.astype(str).str.strip()
    boxes['lesion_id']='radiologist-lesion-1'
    boxes['precontrast_path']='';boxes['postcontrast_path']='';boxes['subtraction_path']=''
    boxes['data_source']='TCIA Duke Breast Cancer MRI Annotation_Boxes.xlsx'
    radiology=boxes[['patient_id','lesion_id','precontrast_path','postcontrast_path','subtraction_path',
                     'row_start','row_end','column_start','column_end','slice_start','slice_end','data_source']]

    raw=pd.read_excel(clinical_xlsx,sheet_name='Data',header=1)
    raw=raw[raw['Patient ID'].notna()].copy();raw['Patient ID']=raw['Patient ID'].astype(str).str.strip()
    raw=raw[raw['Patient ID'].isin(set(radiology.patient_id))].copy()
    raw=raw.sort_values('Patient ID',key=lambda series:series.map(natural_id))
    pathology=pd.DataFrame({
        'patient_id':raw['Patient ID'],'pathology_lesion_id':'radiologist-lesion-1',
        'er_status':raw['ER'].map(lambda value:decode(value,ER)),
        'pr_status':raw['PR'].map(lambda value:decode(value,ER)),
        'her2_status':raw['HER2'].map(lambda value:decode(value,HER2)),
        'molecular_subtype':raw['Mol Subtype'].map(lambda value:decode(value,SUBTYPE)),
        'nottingham_grade':raw['Nottingham grade'].map(lambda value:decode(value,NOTTINGHAM)),
        'histologic_type':raw['Histologic type'].map(lambda value:decode(value,HISTOLOGY)),
        'tumor_side':raw['Tumor Location'].fillna('').astype(str),
        'tumor_position':raw['Position'].fillna('').astype(str),
    })

    joined=radiology.merge(pathology,left_on=['patient_id','lesion_id'],
                            right_on=['patient_id','pathology_lesion_id'],how='left',indicator=True)
    joined['cohort']=['development_1_15' if index<15 else 'holdout_16_30' for index in range(len(joined))]
    joined['unique_radiology_id']=~radiology.duplicated(['patient_id','lesion_id'],keep=False)
    joined['unique_pathology_id']=~pathology.duplicated(['patient_id','pathology_lesion_id'],keep=False)
    joined['match_status']=joined.apply(
        lambda row:'matched' if row['_merge']=='both' and row['unique_radiology_id'] and row['unique_pathology_id']
        else 'missing pathology' if row['_merge']!='both' else 'ambiguous key',axis=1)
    evaluation=joined[['cohort','patient_id','lesion_id','pathology_lesion_id','match_status',
                       'er_status','pr_status','her2_status','molecular_subtype','nottingham_grade',
                       'histologic_type','tumor_side','tumor_position']]
    output.mkdir(parents=True,exist_ok=True)
    radiology.to_csv(output/'duke_breast_first30_radiology.csv',index=False)
    pathology.to_csv(output/'duke_breast_first30_pathology.csv',index=False)
    evaluation.to_csv(output/'duke_first30_matching_evaluation.csv',index=False)
    rules={
        'development_cases':'Breast_MRI_001 through Breast_MRI_015',
        'holdout_cases':'Breast_MRI_016 through Breast_MRI_030',
        'rules':['Normalize and require exact patient_id.','Require one radiology lesion key per patient.',
                 'Require one pathology lesion key per patient.','Match patient_id plus lesion_id/pathology_lesion_id.',
                 'Do not assign missing or non-unique keys.'],
    }
    (output/'duke_matching_rules.json').write_text(json.dumps(rules,indent=2))
    return evaluation


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('annotation_xlsx',type=Path)
    parser.add_argument('clinical_xlsx',type=Path);parser.add_argument('output',type=Path)
    arguments=parser.parse_args();result=prepare(arguments.annotation_xlsx,arguments.clinical_xlsx,arguments.output)
    print(result.groupby(['cohort','match_status']).size().to_string())
