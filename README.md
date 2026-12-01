# RAPTOR
Research MVP for de-identified data only. Python 3.10–3.12 recommended.

## Run
From this folder:
```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Windows PowerShell: use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` instead. Open http://localhost:8501.

## Clinical workflow
Load the 20-report demo or import CSV/XLSX. Required columns: patient_id, exam_date (ISO YYYY-MM-DD), report_text. Optional: modality, pathology, finding_id, measurement, unit, histopathology, indication, protocol, treatment, outcome. One row per report/finding; for this MVP use one finding per report. Use stable finding IDs and consistent units. Structured fields must be supplied or manually entered; no LLM extraction is implemented. Approve each report, approve each patient summary, enter reviewer and authorize. Patient and cohort tabs unlock. Corrections invalidate affected summary and clinical release. Original report text is preserved in session. Summaries are deterministic editable timelines, not AI-generated. Template is a manual draft scaffold.

## Model evaluation
Independent CSV/XLSX import works without clinical release. Use data/benchmark_demo.csv as schema example. Map reference and prediction columns, optionally condition, choose normalized exact match or numeric MAE, authorize and evaluate. For robustness, import paired clean/perturbed predictions generated externally. Scores by condition are descriptive, not paired statistical inference. Exact match is not semantic clinical accuracy. No live model calls. For longitudinal monitoring use date or version as condition. Export results as CSV.

## Team integration
Replace synthetic data with de-identified public or authorized data; no public clinical dataset is bundled. Add extraction adapter, semantic evaluation, paired robustness analysis, authenticated approval, durable versioned database, real DICOM/histology viewers and institutional template rendering. Current session state is temporary; refreshing/restarting may lose approvals. Do not deploy with PHI or use for clinical decisions. No authentication or security validation. Python syntax checked; full browser workflow not tested.

## App and website launch options
Both use the same responsive Streamlit interface and Python backend.
- Mac: run `bash launch_mac.command` in Terminal. Windows: run `launch_windows.bat`. Python must already be installed.
- Website: push this folder to a Git repository and deploy app.py with a Streamlit-compatible hosting service. Alternatively run `docker build -t raptor .` then `docker run --rm -p 8501:8501 raptor` on a server. Configure HTTPS and access restrictions before any authorized deployment. Public demos must use synthetic or appropriately licensed de-identified data only.
- App-like window: open the running site in Chrome or Edge and use the browser menu to install the site as an app or create an app shortcut, where supported. On iPad/iPhone open the hosted HTTPS URL in Safari, Share > Add to Home Screen. This is not a native iOS/Android app or offline PWA; a running backend and network connection are required.
- The included demo is synthetic; no prostate dataset is bundled. Launch scripts and Docker configuration are supplied but not runtime-tested in this environment.
