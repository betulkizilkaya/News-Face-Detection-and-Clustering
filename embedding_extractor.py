import os

import numpy as np
import pandas as pd
from deepface import DeepFace

from config import OUTPUT_DIR


def extract_embeddings(face_records):
    """Extract FaceNet embeddings from detected face images."""

    embeddings = []
    valid_records = []

    total_faces = len(face_records)

    for index, record in enumerate(face_records, start=1):
        face_path = record["face_path"]

        try:
            print(
                f"[{index}/{total_faces}] "
                f"Extracting embedding: {face_path}"
            )

            result = DeepFace.represent(
                img_path=face_path,
                model_name="Facenet",
                enforce_detection=False,
            )

            embedding = result[0]["embedding"]

            embeddings.append(embedding)
            valid_records.append(record)

            print("✓ Embedding generated successfully.")

        except Exception as error:
            print(
                f"✗ Failed to extract embedding: "
                f"{face_path} | Error: {error}"
            )

    return np.array(embeddings), valid_records


def run():
    """Load face records, extract embeddings, and save the results."""

    face_records_path = os.path.join(
        OUTPUT_DIR,
        "face_records.csv",
    )

    face_records = pd.read_csv(
        face_records_path
    ).to_dict("records")

    embeddings, valid_records = extract_embeddings(face_records)

    embeddings_path = os.path.join(
        OUTPUT_DIR,
        "embeddings.npy",
    )

    valid_records_path = os.path.join(
        OUTPUT_DIR,
        "valid_records.csv",
    )

    np.save(
        embeddings_path,
        embeddings,
    )

    pd.DataFrame(
        valid_records
    ).to_csv(
        valid_records_path,
        index=False,
    )

    print(
        f"\n✓ A total of {len(valid_records)} embeddings were saved."
    )
    print(f"✓ Embedding file: {embeddings_path}")
    print(f"✓ Valid records file: {valid_records_path}")

    return embeddings, valid_records


if __name__ == "__main__":
    run()