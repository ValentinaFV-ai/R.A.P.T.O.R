#!/usr/bin/env python3
"""Make the downloaded Duke folder directly consumable by the RAPTOR breast demo."""

from pathlib import Path
import argparse
import csv
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("download_root", type=Path)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    source = args.project / "data" / "duke_breast_first30"
    radiology_source = source / "duke_breast_first30_radiology.csv"
    pathology_source = source / "duke_breast_first30_pathology.csv"
    args.download_root.mkdir(parents=True, exist_ok=True)
    with radiology_source.open(newline="", encoding="utf-8") as input_stream:
        rows = list(csv.DictReader(input_stream))
        fields = list(rows[0])
    for row in rows:
        patient = row["patient_id"]
        row["precontrast_path"] = f"{patient}/precontrast"
        row["postcontrast_path"] = f"{patient}/postcontrast_1"
        row["subtraction_path"] = ""
    output = args.download_root / "duke_breast_first30_radiology.csv"
    with output.open("w", newline="", encoding="utf-8") as output_stream:
        writer = csv.DictWriter(output_stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(pathology_source, args.download_root / pathology_source.name)
    print(output)


if __name__ == "__main__":
    main()
