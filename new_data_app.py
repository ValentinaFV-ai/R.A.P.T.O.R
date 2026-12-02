"""Beta workflow for profiling, de-duplicating, viewing, and linking new data."""

from __future__ import annotations

import hashlib
import json
import os
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import streamlit as st


TRANSFORMS = ("alphanumeric", "exact_text", "integer", "date", "laterality", "numeric")


def _read_table(upload) -> pd.DataFrame:
    name = upload.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(upload, dtype=object).fillna("")
    return pd.read_csv(upload, dtype=object, keep_default_na=False)


def _guess_id(columns) -> str:
    ranked = ("patient_id", "patientid", "subject_id", "subjectid", "mrn", "case_id", "id")
    normalized = {re.sub(r"[^a-z0-9]", "", str(column).lower()): column for column in columns}
    for candidate in ranked:
        key = re.sub(r"[^a-z0-9]", "", candidate)
        if key in normalized:
            return normalized[key]
    return list(columns)[0]


def _profile(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        raw = frame[column]
        text = raw.astype(str).str.strip()
        present = text.ne("") & text.str.lower().ne("nan")
        numeric = pd.to_numeric(raw.where(present), errors="coerce")
        values = raw[present]
        row = {
            "column": column,
            "inferred type": "numeric" if present.any() and numeric.notna().mean() >= 0.9 else "text",
            "non-missing": int(present.sum()),
            "missing": int((~present).sum()),
            "unique": int(values.astype(str).nunique()),
            "most frequent": "" if values.empty else str(values.astype(str).mode().iloc[0])[:80],
        }
        if row["inferred type"] == "numeric":
            row.update(
                minimum=numeric.min(), median=numeric.median(), mean=numeric.mean(), maximum=numeric.max()
            )
        else:
            row.update(minimum="", median="", mean="", maximum="")
        rows.append(row)
    return pd.DataFrame(rows)


def _norm(value, transform: str) -> str:
    value = "" if pd.isna(value) else str(value).strip()
    if not value:
        return ""
    if transform == "exact_text":
        return " ".join(value.casefold().split())
    if transform == "alphanumeric":
        return re.sub(r"[^a-z0-9]", "", value.casefold())
    if transform == "integer":
        number = pd.to_numeric(value, errors="coerce")
        return "" if pd.isna(number) else str(int(number))
    if transform == "numeric":
        number = pd.to_numeric(value, errors="coerce")
        return "" if pd.isna(number) else f"{float(number):.6g}"
    if transform == "date":
        parsed = pd.to_datetime(value, errors="coerce")
        return "" if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")
    if transform == "laterality":
        key = re.sub(r"[^a-z]", "", value.casefold())
        if key in {"l", "left", "lt"}:
            return "left"
        if key in {"r", "right", "rt"}:
            return "right"
        if key in {"b", "bilateral", "both"}:
            return "bilateral"
        return key
    raise ValueError(f"Unsupported transform: {transform}")


def _local_rules(rad: pd.DataFrame, path: pd.DataFrame, rad_id: str, path_id: str) -> pd.DataFrame:
    rows = [{"radiology_column": rad_id, "pathology_column": path_id, "transform": "alphanumeric"}]
    used = {path_id}
    for left in rad.columns:
        if left == rad_id:
            continue
        scores = sorted(
            ((SequenceMatcher(None, str(left).casefold(), str(right).casefold()).ratio(), right)
             for right in path.columns if right not in used),
            reverse=True,
        )
        if scores and scores[0][0] >= 0.72:
            right = scores[0][1]
            label = f"{left} {right}".lower()
            transform = "laterality" if any(x in label for x in ("side", "later")) else "alphanumeric"
            rows.append({"radiology_column": left, "pathology_column": right, "transform": transform})
            used.add(right)
    return pd.DataFrame(rows)


def _schema_profile(frame: pd.DataFrame) -> list[dict]:
    """Return schema only: no cell values are sent to the model."""
    profile = _profile(frame)
    return profile[["column", "inferred type", "non-missing", "unique"]].to_dict("records")


def _ai_rules(rad: pd.DataFrame, path: pd.DataFrame, rad_id: str, path_id: str,
              api_key: str, model: str) -> pd.DataFrame:
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError("The openai package is not installed. Restart after installing requirements.txt.") from error
    schema = {
        "type": "object",
        "properties": {
            "rules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "radiology_column": {"type": "string", "enum": list(map(str, rad.columns))},
                        "pathology_column": {"type": "string", "enum": list(map(str, path.columns))},
                        "transform": {"type": "string", "enum": list(TRANSFORMS)},
                    },
                    "required": ["radiology_column", "pathology_column", "transform"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["rules"],
        "additionalProperties": False,
    }
    payload = {
        "radiology_schema": _schema_profile(rad),
        "pathology_schema": _schema_profile(path),
        "required_patient_rule": {"radiology_column": rad_id, "pathology_column": path_id},
        "allowed_transforms": list(TRANSFORMS),
    }
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        instructions=(
            "Propose conservative deterministic equality rules linking radiology lesions to pathology rows. "
            "Use the patient rule first. Add only semantically equivalent fields such as lesion number, date, "
            "or laterality. Do not invent columns and do not use outcomes as linkage features."
        ),
        input=json.dumps(payload),
        text={"format": {"type": "json_schema", "name": "matching_rules", "strict": True, "schema": schema}},
    )
    parsed = json.loads(response.output_text)
    rules = pd.DataFrame(parsed["rules"])
    if rules.empty:
        raise RuntimeError("The model returned no matching rules.")
    required = ((rules.radiology_column == rad_id) & (rules.pathology_column == path_id)).any()
    if not required:
        rules = pd.concat([pd.DataFrame([{"radiology_column": rad_id, "pathology_column": path_id,
                                          "transform": "alphanumeric"}]), rules], ignore_index=True)
    return rules.drop_duplicates().reset_index(drop=True)


def _apply_rules(rad: pd.DataFrame, path: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    rules = rules.dropna().copy()
    if rules.empty:
        raise ValueError("At least one rule is required.")
    lookup = {}
    for index, row in path.iterrows():
        key = tuple(_norm(row[item.pathology_column], item.transform) for _, item in rules.iterrows())
        if all(key):
            lookup.setdefault(key, []).append(index)
    output = []
    for index, row in rad.iterrows():
        key = tuple(_norm(row[item.radiology_column], item.transform) for _, item in rules.iterrows())
        candidates = lookup.get(key, []) if all(key) else []
        output.append({"radiology_index": index, "match_count": len(candidates),
                       "pathology_index": candidates[0] if len(candidates) == 1 else "",
                       "match_status": "unique" if len(candidates) == 1 else "unmatched" if not candidates else "ambiguous"})
    return pd.DataFrame(output)


def _pairing_table(matches: pd.DataFrame, rad: pd.DataFrame, path: pd.DataFrame) -> pd.DataFrame:
    radiology = rad.copy()
    radiology.insert(0, "radiology_index", radiology.index)
    radiology = radiology.rename(columns={column: f"radiology__{column}" for column in rad.columns})
    pathology = path.copy()
    pathology.insert(0, "pathology_index", pathology.index)
    pathology = pathology.rename(columns={column: f"pathology__{column}" for column in path.columns})
    working = matches.copy()
    working["pathology_index"] = pd.to_numeric(working.pathology_index, errors="coerce")
    return (working.merge(radiology, on="radiology_index", how="left")
                   .merge(pathology, on="pathology_index", how="left"))


def new_data_demo(root) -> None:
    st.header("Upload New Data (beta)")
    st.caption("Profile, de-duplicate, inspect, and link a new radiology dataset without changing the bundled demos.")

    st.subheader("1. Upload and profile")
    radiology_file = st.file_uploader("Radiology manifest (CSV or Excel)", type=["csv", "xlsx", "xls"], key="beta_rad")
    if radiology_file is None:
        st.info("Upload a radiology manifest to begin.")
        return
    try:
        radiology = _read_table(radiology_file)
    except Exception as error:
        st.error(f"Radiology table could not be read: {error}")
        return
    if radiology.empty or not len(radiology.columns):
        st.error("The radiology manifest is empty.")
        return
    st.dataframe(_profile(radiology), hide_index=True, use_container_width=True)
    rad_id = st.selectbox("Radiology patient-ID column", list(radiology.columns),
                          index=list(radiology.columns).index(_guess_id(radiology.columns)))

    st.subheader("2. Remove in-house validation overlap")
    validation_file = st.file_uploader("In-house validation table (optional)", type=["csv", "xlsx", "xls"], key="beta_val")
    filtered = radiology.copy()
    if validation_file is not None:
        try:
            validation = _read_table(validation_file)
            validation_id = st.selectbox("Validation patient-ID column", list(validation.columns),
                                         index=list(validation.columns).index(_guess_id(validation.columns)))
            excluded = {_norm(value, "alphanumeric") for value in validation[validation_id]}
            mask = filtered[rad_id].map(lambda value: _norm(value, "alphanumeric")).isin(excluded)
            removed_patients = filtered.loc[mask, rad_id].astype(str).nunique()
            removed_rows = int(mask.sum())
            filtered = filtered.loc[~mask].copy()
            st.success(f"Removed {removed_rows} rows from {removed_patients} overlapping patients; "
                       f"{filtered[rad_id].astype(str).nunique()} patients remain.")
        except Exception as error:
            st.error(f"Validation exclusion could not run: {error}")
    st.download_button("Download filtered manifest.csv", filtered.to_csv(index=False),
                       "manifest.csv", mime="text/csv", use_container_width=True)

    st.subheader("3. Radiologic images")
    st.caption("Upload one NIfTI volume/overlay set or one DICOM series/ZIP. Format is detected automatically.")
    from upload_viewer import uploaded_viewer
    uploaded_viewer()

    st.subheader("4. Optional radiology–pathology linkage")
    pathology_file = st.file_uploader("Pathology table (optional)", type=["csv", "xlsx", "xls"], key="beta_path")
    if pathology_file is None:
        st.info("Upload pathology data to develop matching rules.")
        return
    try:
        pathology = _read_table(pathology_file)
    except Exception as error:
        st.error(f"Pathology table could not be read: {error}")
        return
    st.dataframe(_profile(pathology), hide_index=True, use_container_width=True)
    path_id = st.selectbox("Pathology patient-ID column", list(pathology.columns),
                           index=list(pathology.columns).index(_guess_id(pathology.columns)))
    st.caption("Only column names, inferred types, counts, and cardinalities are sent to OpenAI—no cell values or images.")
    model = st.text_input("OpenAI model", value=os.environ.get("RAPTOR_OPENAI_MODEL", "gpt-5-mini"))
    api_key = st.text_input("OpenAI API key", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
    consent = st.checkbox("I confirm the uploaded schemas may be sent to the OpenAI API.")
    local = _local_rules(filtered, pathology, rad_id, path_id)
    if "beta_rules" not in st.session_state:
        st.session_state.beta_rules = local
    make_local, make_ai = st.columns(2)
    if make_local.button("Suggest rules locally", use_container_width=True):
        st.session_state.beta_rules = local
    if make_ai.button("Ask ChatGPT for rules", type="primary", use_container_width=True,
                      disabled=not (api_key and consent)):
        try:
            with st.spinner("Generating conservative matching rules…"):
                st.session_state.beta_rules = _ai_rules(filtered, pathology, rad_id, path_id, api_key, model)
            st.success("Rules generated. Review them before evaluation.")
        except Exception as error:
            st.error(f"ChatGPT rule generation failed: {error}")
    rules = st.data_editor(st.session_state.beta_rules, num_rows="dynamic", hide_index=True,
                           column_config={
                               "radiology_column": st.column_config.SelectboxColumn(options=list(filtered.columns), required=True),
                               "pathology_column": st.column_config.SelectboxColumn(options=list(pathology.columns), required=True),
                               "transform": st.column_config.SelectboxColumn(options=list(TRANSFORMS), required=True),
                           }, use_container_width=True)
    if st.button("Run matching", type="primary"):
        try:
            matches = _apply_rules(filtered, pathology, rules)
            pairing = _pairing_table(matches, filtered, pathology)
            st.session_state.beta_matching = (matches, pairing, filtered, pathology)
        except Exception as error:
            st.error(f"Matching failed: {error}")
    if "beta_matching" in st.session_state:
        matches, pairing, source_radiology, source_pathology = st.session_state.beta_matching
        status = matches.match_status.value_counts()
        one, two, three = st.columns(3)
        one.metric("Unique pairings", int(status.get("unique", 0)))
        two.metric("Ambiguous", int(status.get("ambiguous", 0)))
        three.metric("Unmatched", int(status.get("unmatched", 0)))
        view_pairs, view_sources = st.columns(2)
        if view_pairs.button("View pairing table", use_container_width=True):
            st.session_state.beta_show_pairing = not st.session_state.get("beta_show_pairing", False)
        if view_sources.button("View source dataframes", use_container_width=True):
            st.session_state.beta_show_sources = not st.session_state.get("beta_show_sources", False)
        if st.session_state.get("beta_show_pairing", False):
            st.markdown("#### Pairing table")
            st.dataframe(pairing, hide_index=True, use_container_width=True)
        if st.session_state.get("beta_show_sources", False):
            left, right = st.columns(2)
            with left:
                st.markdown("#### Filtered radiology source")
                st.dataframe(source_radiology, hide_index=True, use_container_width=True)
            with right:
                st.markdown("#### Pathology source")
                st.dataframe(source_pathology, hide_index=True, use_container_width=True)
        st.download_button("Download pairing table", pairing.to_csv(index=False),
                           "raptor_pairing_table.csv", mime="text/csv")
