import csv
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path("./bottle")


def get_png_directories(data_dir: Path = DATA_DIR) -> list[Path]:
  """Zwraca posortowaną listę unikalnych katalogów zawierających pliki .png."""
  target_dirs = {
    png_file.parent
    for png_file in data_dir.rglob("*.png")
    if "ground_truth" not in png_file.parts
  }
  return sorted(target_dirs)


def get_mask_path(image_path: Path, dataset_root: Path) -> Path | None:
  """Zwraca ścieżkę do maski zawartej w ground_truth lub None, w przypadku jej braku"""
  defect_type = image_path.parent.name

  if defect_type == "good":
    return None

  mask_filename = f"{image_path.stem}_mask.png"
  mask_path = dataset_root / "ground_truth" / defect_type / mask_filename

  return mask_path if mask_path.exists() else None


def extract_metadata(dirs: list[Path]) -> None:
  with open("metadata.csv", "w", newline="", encoding="utf-8") as csvfile:
    columns = [
      "rel_path",
      "split",
      "anomaly_type",
      "is_anomaly",
      "width",
      "height",
      "channels",
      "mean_intensity",
      "std_intensity",
      "defect_pixel_count",
      "defect_area_pct",
    ]
    writer = csv.DictWriter(csvfile, fieldnames=columns)
    writer.writeheader()

    for directory in dirs:
      for image in directory.rglob("*.png"):
        im = cv2.imread(str(image))
        if im is None:
          continue

        h, w, c = im.shape
        mean_intensity = im.mean()
        std_intensity = im.std()
        split = image.parent.parts[1]
        anomaly_type = image.parent.name
        is_anomaly = int(anomaly_type != "good")
        mask_path = get_mask_path(image, DATA_DIR)
        if mask_path is not None:
          mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
          defect_pixel_count = int(np.count_nonzero(mask))
          defect_area_pct = float(defect_pixel_count / (h * w))
        else:
          defect_pixel_count = 0
          defect_area_pct = 0.0

        writer.writerow(
          {
            "rel_path": str(image.relative_to(DATA_DIR)),
            "split": split,
            "anomaly_type": anomaly_type,
            "is_anomaly": is_anomaly,
            "width": w,
            "height": h,
            "channels": c,
            "mean_intensity": round(mean_intensity, 2),
            "std_intensity": round(std_intensity, 2),
            "defect_pixel_count": defect_pixel_count,
            "defect_area_pct": round(defect_area_pct * 100, 2),
          }
        )


if __name__ == "__main__":
  png_dirs = get_png_directories()
  for directory in png_dirs:
    print(directory)
  extract_metadata(png_dirs)
