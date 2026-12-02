## RAPTOR V15 

# Disclaimer
The github repo is not fully updated due to issues with uploading via VPN. The google drive has all required files to run the demo. Please use the One-step Google Colab launch below to run the demonstration.

Google Colab link: https://drive.google.com/file/d/1xOyqB2TuEbT7CGrEamEZbeKr7qusU7KM/view?usp=drive_link 
All files that need to be uploaded to this repository are in the following link in the same formatting that would be in this repository: https://drive.google.com/drive/folders/1MKbCq4VBMFLIj29hGi0CXwvGqjjDCokO?usp=drive_link

# Dual first-30 demos
The landing screen asks the user to open either the prostate cancer or breast cancer demo before loading any analysis dependencies. Both demos are limited to 30 patients.
Prostate uses the first 30 patients in RAPTOR_first100_manifest.csv plus the consolidated RAPTOR_prostate_first30_pathology.csv.
Breast uses data/duke_breast_first30/duke_breast_first30_radiology.csv and duke_breast_first30_pathology.csv. These tables are deliberately separated; Run Duke lesion–pathology matching reconstructs the lesion-level linkage.
Duke linkage rules were developed on cases 1–15 and applied unchanged to cases 16–30. The included audit matched 15/15 development and 15/15 holdout cases uniquely. Missing or duplicated keys are not assigned.

# Upload New Data (beta)
The third landing option accepts a radiology CSV/Excel manifest, produces R-style per-column summaries, and removes every radiology row belonging to a patient present in an optional in-house validation table. The filtered manifest is downloadable. NIfTI and DICOM uploads use the existing automatic image router.
An optional pathology table enables editable deterministic linkage rules. Rules can be suggested locally or through the OpenAI Responses API. The API request contains schema metadata only (column names, inferred types, non-missing counts, and cardinalities), never uploaded cell values or images. The user must supply an API key and explicitly consent before the request. Matching runs once across the filtered manifest and reports unique, ambiguous, and unmatched rows. Buttons reveal the complete pairing table and both source dataframes on demand.

# Lightweight execution
The Streamlit landing page uses lazy imports and MRI preparation is deferred until Load selected scan is pressed. The matching engine stages only gland/lesion/sector masks, builds modified Barzell sectors in memory, normalizes numeric pathology values, processes patients with four CPU workers, and persists small result caches. On the test system, the first-30 matching cold run was about 6.8 seconds; CDR was about 5.9 seconds and a persistent CDR cache hit about 0.01 seconds.
The image router detects NIfTI versus DICOM. NIfTI retains the synchronized three-volume viewer and optional lesion masks. DICOM uses a PACS-style series viewer with scrolling, auto-window, manual window/level, zoom, pan, invert, lesion overlay visibility and fullscreen. Prostate NIfTI arrays are cached as display-ready uint8 volumes and downsampled only for browser display.

# One-step Google Colab launch
Open notebooks/Launch_RAPTOR_Colab.ipynb from Google Drive and choose Runtime → Run all. You must add a shortcut to MyDrive by going to RAPTOR > Organize > Add Shortcut > My Drive using the link: https://drive.google.com/drive/folders/1bCODY0bsfJachqyyVbMTgTUFJW5Gg1gI?usp=sharing. It is a launcher only: it does not execute the analysis notebook. The single code cell mounts Drive, locates the extracted RAPTOR application and MRI directory, copies the small application files to /content, installs missing dependencies, starts Streamlit, and provides both an embedded site and a new-tab link.
The launcher sets RAPTOR_LOCAL_MRI_CACHE=/content/raptor_mri_cache. Each patient is copied from mounted Drive to Colab local storage the first time that patient is opened or processed, so later viewer reruns are local. The cache is temporary and disappears when the Colab runtime resets.
The executable analysis buttons are connected as follows:
Run matching pipeline calls pipeline.run_pipeline(), which runs the matching logic ported from the notebook into fusion_algorithm.py.
Calculate Clara and PROMIS CDR calls cdr_analysis.lesion_level_cdr().

Viewer overlay toggles and fullscreen controls change the display only; they do not start an analysis job.

# Matched first-100 interface data
The app defaults to data/RAPTOR_first100_manifest.csv, a lesion-level datasheet with 100 patients and one row per provided PROMIS lesion (or one empty-lesion row for a scan without a provided lesion). Repeated patient IDs therefore represent separate lesions on the same MRI, not repeat scans. RepeatNumber is intentionally omitted. The bundled biopsy reports are filtered to those same patient IDs before charts, tables, fusion, or hover results are produced. Clara lesions are 26-connected components; zero-voxel 
Clara or PROMIS masks are not displayed or counted as lesions.
Replace root app.py, viewer.py, integration.py, benchmarks.py, requirements.txt and README.md. Keep existing assets, data/example_case and .streamlit. Run the supplied notebook in Colab with its configured imaging and biopsy files, then upload lesion_rad_path.csv. Raw PROMIS radiology and zone pathology files are accepted separately; no manual verification gate. Independent matched prediction/reference CSV is required for diagnostic metrics. The bundled patient biopsy summary is patient-level, not spatial lesion confirmation. No hypothetical Gleason score is shown. MRI volumes are computed from native masks. No clinical use.

# V16 bundled team data
The supplied PROMIS radiology CSV and all individual pathology CSVs load automatically. Uploads replace the corresponding bundled input for the current session. The original Excel input and notebook are included for reproducibility. The notebook is not executed by Streamlit; run it separately in Colab with its required MRI and biopsy-zone masks, then upload lesion_rad_path.csv (or place it in data/). Only the bundled example has MRI volumes in this release. No fusion results or diagnostic metrics are fabricated. Confirm redistribution permission and absence of identifiable information or credentials before committing the package to GitHub.

# V17: server-side notebook pipeline
Click Run radiology–pathology pipeline in Streamlit. The computational cells of the supplied notebook are ported to fusion_algorithm.py; the original notebook is retained. No Colab or Google Drive is required. Results are cached and generated in isolated temporary directories. Add imaging under data/MRI/P-<id>/ using the original CSV filenames. The existing example_case folder is supported for P-10104751. Missing masks, differing grids and ambiguous biopsy dates remain unresolved; no registration is inferred. The notebook's fusion evaluates reference contours, not independent CLARA detection. Targeted biopsy roster and full imaging remain unavailable. Only deploy data you have permission to redistribute.
