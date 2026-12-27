"""Shared ADNI and OASIS-3 preprocessing for mapped NIfTI files."""

import argparse
import csv
import os
from pathlib import Path

from mxai.config import DATA_DIR, RESULTS_DIR


def transform(source, template, destination):
    from mxai.data import adni_preprocess as pre

    image, _ = pre.n4_bias_field_correction(str(source))
    registered = pre.registration(pre.skull_strip(image), str(template))
    result = pre.resize_image(pre.normalize_zscore(registered), (128, 128, 128))
    pre.sitk.WriteImage(result, str(destination))


def prepare(cohort, mapping, template, output_dir, output_map):
    import SimpleITK as sitk

    if not mapping.is_file() or not template.is_file():
        raise ValueError(f"Expected a mapping CSV at {mapping} and MRI template at {template}")
    if (
        output_map.resolve() in {mapping.resolve(), template.resolve()}
        or output_map.suffix.lower() != ".csv"
    ):
        raise ValueError("Use a separate .csv file for the processed mapping.")
    with mapping.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"subject_id", "file_path"} <= rows[0].keys():
        raise ValueError(
            "The mapping needs subject_id and file_path columns and at least one scan."
        )
    jobs = {}
    for row in rows:
        if not row.get("file_path"):
            raise ValueError("Each input row needs a file_path.")
        source = Path(row["file_path"]).expanduser()
        if not source.is_absolute():
            source = mapping.parent / source
        if not row["subject_id"] or not source.name.endswith((".nii", ".nii.gz")):
            raise ValueError("Each row needs a subject ID and a NIfTI path.")
        dest = output_dir / source.name
        if source.resolve() == dest.resolve() or dest.name in jobs:
            raise ValueError("Use a separate output directory and unique scan filenames.")
        jobs[dest.name] = (source, dest, row["subject_id"])

    fields = ["subject_id", "processed_path"]
    if cohort == "adni":
        fields.insert(1, "file_path")
    records = {}
    if output_map.exists():
        with output_map.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or []) != set(fields):
                raise ValueError(
                    "Existing output has different columns. Supply a new --output-map."
                )
            for row in reader:
                path = Path(row["processed_path"])
                if path.name not in jobs or path.name in records:
                    raise ValueError(
                        "Existing output is for a different mapping. Supply a new --output-map."
                    )
                source, dest, subject = jobs[path.name]
                if (
                    path.resolve() != dest.resolve()
                    or subject != row["subject_id"]
                    or (cohort == "adni" and source.resolve() != Path(row["file_path"]).resolve())
                ):
                    raise ValueError("Existing output does not match the requested inputs.")
                records[path.name] = row

    for source, dest, _ in jobs.values():
        if not dest.is_file() and not source.is_file():
            raise FileNotFoundError(
                f"Missing input image {source}. Check --mapping and the mounted directories."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_map.parent.mkdir(parents=True, exist_ok=True)
    for number, (source, dest, subject) in enumerate(jobs.values(), 1):
        if not dest.exists():
            temp = dest.with_name(f".{os.getpid()}-{dest.name}")
            try:
                transform(source, template, temp)
                if sitk.ReadImage(str(temp)).GetSize() != (128, 128, 128):
                    raise ValueError("Unexpected output dimensions")
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        elif sitk.ReadImage(str(dest)).GetSize() != (128, 128, 128):
            raise ValueError(
                f"Unexpected image dimensions at {dest}. Use a fresh output directory."
            )
        if dest.name not in records:
            record = {"subject_id": subject, "processed_path": str(dest)}
            if cohort == "adni":
                record["file_path"] = str(source)
            records[dest.name] = record
            temp = output_map.with_name(f".{os.getpid()}-{output_map.name}")
            with temp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records.values())
            temp.replace(output_map)
        if number % 100 == 0 or number == len(jobs):
            print(f"{cohort}: {number}/{len(jobs)} images ready", flush=True)


def main(cohort=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if cohort is None:
        parser.add_argument("cohort", choices=("adni", "oasis3"))
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--template", type=Path, default=DATA_DIR / "mni152.nii.gz")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-map", type=Path)
    args = parser.parse_args()
    name = cohort or args.cohort
    os.umask(0o077)
    try:
        prepare(
            name,
            args.mapping or RESULTS_DIR / f"{name}_file_mapping.csv",
            args.template,
            args.output_dir or DATA_DIR / f"{name.upper()}_PROCESSED",
            args.output_map
            or RESULTS_DIR
            / (
                "processed_files_mapping.csv"
                if name == "adni"
                else "processed_oasis3_file_mapping.csv"
            ),
        )
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
