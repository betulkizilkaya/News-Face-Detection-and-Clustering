import os

import cv2
import pandas as pd
from retinaface import RetinaFace

from config import FACE_DIR, OUTPUT_DIR


def detect_and_crop_faces(image_paths):
    """Detect, crop, resize, and save faces from the given images."""

    face_records = []
    face_id = 0
    total_images = len(image_paths)

    for index, image_path in enumerate(image_paths, start=1):
        try:
            print(
                f"\n[{index}/{total_images}] "
                f"Searching for faces: {image_path}"
            )

            image = cv2.imread(image_path)

            if image is None:
                print("✗ The image could not be read.")
                continue

            detections = RetinaFace.detect_faces(image_path)

            if not isinstance(detections, dict):
                print("✗ No faces were detected.")
                continue

            print(f"✓ Number of detected faces: {len(detections)}")

            for face_data in detections.values():
                x1, y1, x2, y2 = face_data["facial_area"]

                face_width = x2 - x1
                face_height = y2 - y1

                if face_width < 60 or face_height < 60:
                    print(
                        "✗ The detected face was skipped "
                        "because it was too small."
                    )
                    continue

                image_height, image_width = image.shape[:2]

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(image_width, x2)
                y2 = min(image_height, y2)

                face = image[y1:y2, x1:x2]

                if face.size == 0:
                    print("✗ The cropped face region was empty.")
                    continue

                face = cv2.resize(
                    face,
                    (160, 160),
                )

                face_filename = f"face_{face_id}.jpg"
                face_path = os.path.join(
                    FACE_DIR,
                    face_filename,
                )

                saved_successfully = cv2.imwrite(
                    face_path,
                    face,
                )

                if not saved_successfully:
                    print(f"✗ Failed to save cropped face: {face_path}")
                    continue

                face_records.append(
                    {
                        "face_id": face_id,
                        "source_image": image_path,
                        "face_path": face_path,
                    }
                )

                print(f"✓ Face cropped and saved: {face_path}")

                face_id += 1

        except Exception as error:
            print(
                f"✗ Face detection failed for: "
                f"{image_path} | Error: {error}"
            )

    return face_records


def run():
    """Load image paths, detect faces, and save face records."""

    image_paths_file = os.path.join(
        OUTPUT_DIR,
        "image_paths.csv",
    )

    image_paths = pd.read_csv(
        image_paths_file
    )["image_path"].tolist()

    face_records = detect_and_crop_faces(
        image_paths
    )

    face_records_file = os.path.join(
        OUTPUT_DIR,
        "face_records.csv",
    )

    pd.DataFrame(
        face_records
    ).to_csv(
        face_records_file,
        index=False,
    )

    print(
        f"\n✓ A total of {len(face_records)} faces were cropped."
    )
    print(f"✓ Face records saved to: {face_records_file}")

    return face_records


if __name__ == "__main__":
    run()