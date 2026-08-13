"""Prepare the Fire Dataset for training, validation, and testing."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SEED = 42
CLASS_FOLDERS = {
    "fire_images": "Fire",
    "non_fire_images": "No Fire",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def read_and_validate_images(archive_path):
    """Read images from the ZIP archive and return valid, unique records."""
    records = []
    unreadable = []
    formats = Counter()
    modes = Counter()
    dimensions = Counter()
    seen_hashes = {}
    duplicates = []

    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(
            (item for item in archive.infolist() if not item.is_dir()),
            key=lambda item: item.filename.lower(),
        )

        for member in members:
            path = Path(member.filename)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            source_folder = next(
                (part for part in path.parts if part in CLASS_FOLDERS), None
            )
            if source_folder is None:
                continue

            image_bytes = archive.read(member)
            image_hash = hashlib.sha256(image_bytes).hexdigest()

            try:
                with archive.open(member) as image_file:
                    with Image.open(image_file) as image:
                        image.load()
                        formats[image.format or "Unknown"] += 1
                        modes[image.mode] += 1
                        dimensions[f"{image.width}x{image.height}"] += 1
            except (OSError, UnidentifiedImageError) as error:
                unreadable.append({"filename": member.filename, "error": str(error)})
                continue

            label = CLASS_FOLDERS[source_folder]
            if image_hash in seen_hashes:
                duplicates.append(
                    {
                        "filename": member.filename,
                        "duplicate_of": seen_hashes[image_hash],
                        "label": label,
                        "sha256": image_hash,
                    }
                )
                continue

            seen_hashes[image_hash] = member.filename
            records.append(
                {
                    "archive_path": member.filename,
                    "filename": path.name,
                    "label": label,
                    "sha256": image_hash,
                }
            )

    return records, unreadable, duplicates, formats, modes, dimensions


def stratified_split(records):
    """Split every class independently using a reproducible 70/15/15 ratio."""
    random_generator = random.Random(SEED)
    split_records = []

    for label in ("Fire", "No Fire"):
        class_records = [record.copy() for record in records if record["label"] == label]
        random_generator.shuffle(class_records)

        total = len(class_records)
        train_end = round(total * 0.70)
        validation_end = train_end + round(total * 0.15)

        for index, record in enumerate(class_records):
            if index < train_end:
                record["split"] = "train"
            elif index < validation_end:
                record["split"] = "validation"
            else:
                record["split"] = "test"
            split_records.append(record)

    return split_records


def extract_split_images(archive_path, records, output_directory):
    """Extract each unique image into its assigned class and split folder."""
    if output_directory.exists():
        shutil.rmtree(output_directory)

    for split in ("train", "validation", "test"):
        for label in ("Fire", "No Fire"):
            (output_directory / split / label).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        for record in records:
            destination = output_directory / record["split"] / record["label"]
            destination = destination / record["filename"]
            destination.write_bytes(archive.read(record["archive_path"]))
            record["prepared_path"] = destination.as_posix()


def save_reports(records, unreadable, duplicates, formats, modes, dimensions):
    """Save a transparent record of dataset inspection and splitting."""
    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    original_counts = Counter(record["label"] for record in records)
    for duplicate in duplicates:
        original_counts[duplicate["label"]] += 1
    unique_counts = Counter(record["label"] for record in records)
    split_counts = {
        split: dict(Counter(r["label"] for r in records if r["split"] == split))
        for split in ("train", "validation", "test")
    }

    inspection = {
        "random_seed": SEED,
        "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "original_image_count": sum(original_counts.values()),
        "original_class_counts": dict(original_counts),
        "readable_image_count": sum(original_counts.values()) - len(unreadable),
        "unreadable_count": len(unreadable),
        "unreadable_images": unreadable,
        "exact_duplicate_count": len(duplicates),
        "exact_duplicates_removed": duplicates,
        "unique_image_count": len(records),
        "unique_class_counts": dict(unique_counts),
        "split_counts": split_counts,
        "formats": dict(formats),
        "colour_modes": dict(modes),
        "unique_dimension_count": len(dimensions),
        "most_common_dimensions": dimensions.most_common(10),
    }

    with (results_directory / "dataset_inspection.json").open("w", encoding="utf-8") as file:
        json.dump(inspection, file, indent=2)

    with (results_directory / "split_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["filename", "label", "split", "sha256", "prepared_path"],
        )
        writer.writeheader()
        writer.writerows(
            {key: record[key] for key in writer.fieldnames} for record in records
        )

    return inspection


def main():
    parser = argparse.ArgumentParser(description="Prepare the Fire Dataset.")
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="Path to the downloaded archive.zip file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Prepared dataset folder (default: dataset).",
    )
    args = parser.parse_args()

    if not args.archive.is_file():
        raise SystemExit(f"Dataset archive not found: {args.archive}")
    if not zipfile.is_zipfile(args.archive):
        raise SystemExit("The supplied dataset file is not a valid ZIP archive.")

    print("1/4 Inspecting every image in the archive...")
    records, unreadable, duplicates, formats, modes, dimensions = (
        read_and_validate_images(args.archive)
    )

    found_labels = {record["label"] for record in records}
    if found_labels != {"Fire", "No Fire"}:
        raise SystemExit(
            "Expected both fire_images and non_fire_images folders in the archive."
        )

    print(f"2/4 Removing {len(duplicates)} exact duplicate image copies...")
    records = stratified_split(records)

    print("3/4 Creating reproducible train, validation, and test folders...")
    extract_split_images(args.archive, records, args.output)

    print("4/4 Saving the dataset inspection and split manifest...")
    inspection = save_reports(
        records, unreadable, duplicates, formats, modes, dimensions
    )

    print("\nDataset preparation complete.")
    print(f"Original readable images: {inspection['readable_image_count']}")
    print(f"Exact duplicates removed: {inspection['exact_duplicate_count']}")
    print(f"Unique images used: {inspection['unique_image_count']}")
    for split, counts in inspection["split_counts"].items():
        print(f"{split.title()}: {sum(counts.values())} images - {counts}")


if __name__ == "__main__":
    main()
