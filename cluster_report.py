import os
import shutil

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from config import OUTPUT_DIR


def cluster_faces(embeddings, records):
    """Cluster face embeddings using cosine and Euclidean distance."""

    normalized_embeddings = normalize(embeddings)

    results = []

    configurations = [
        {
            "name": "cosine",
            "data": normalized_embeddings,
            "metric": "cosine",
            "eps": 0.25,
        },
        {
            "name": "euclidean",
            "data": normalized_embeddings,
            "metric": "euclidean",
            "eps": 0.50,
        },
    ]

    for configuration in configurations:
        clustering = DBSCAN(
            eps=configuration["eps"],
            min_samples=3,
            metric=configuration["metric"],
        ).fit(configuration["data"])

        labels = clustering.labels_

        valid_mask = labels != -1
        valid_labels = labels[valid_mask]
        unique_clusters = set(valid_labels)

        if len(unique_clusters) >= 2:
            score = silhouette_score(
                configuration["data"][valid_mask],
                valid_labels,
                metric=configuration["metric"],
            )
        else:
            score = -1

        noise_count = list(labels).count(-1)

        results.append(
            {
                "name": configuration["name"],
                "labels": labels,
                "score": score,
                "cluster_count": len(unique_clusters),
                "noise_count": noise_count,
            }
        )

        print(
            f"{configuration['name']} | "
            f"Silhouette score: {score:.4f} | "
            f"Clusters: {len(unique_clusters)} | "
            f"Noise samples: {noise_count}"
        )

    # Both cosine and Euclidean distance were evaluated.
    # Although Euclidean distance produced a slightly higher silhouette score,
    # it also resulted in more noise samples.
    # Cosine distance was selected because it produced a similar score
    # with fewer noise samples.
    selected_metric = "cosine"

    selected_result = next(
        result for result in results if result["name"] == selected_metric
    )

    print(f"\nSelected distance metric: {selected_result['name']}")

    for index, label in enumerate(selected_result["labels"]):
        records[index]["cluster"] = int(label)
        records[index]["distance_metric"] = selected_result["name"]

    comparison_data = [
        {
            "metric": result["name"],
            "silhouette_score": result["score"],
            "cluster_count": result["cluster_count"],
            "noise_count": result["noise_count"],
        }
        for result in results
    ]

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "metric_comparison.csv",
    )

    pd.DataFrame(comparison_data).to_csv(
        comparison_path,
        index=False,
    )

    print(f"Metric comparison saved to: {comparison_path}")

    return records


def save_cluster_images(records):
    """Copy detected face images into separate cluster folders."""

    preview_directory = os.path.join(
        OUTPUT_DIR,
        "cluster_preview",
    )

    if os.path.exists(preview_directory):
        shutil.rmtree(preview_directory)

    os.makedirs(preview_directory, exist_ok=True)

    dataframe = pd.DataFrame(records)
    valid_records = dataframe[dataframe["cluster"] != -1]

    for cluster_id, group in valid_records.groupby("cluster"):
        cluster_directory = os.path.join(
            preview_directory,
            f"cluster_{int(cluster_id)}",
        )

        os.makedirs(cluster_directory, exist_ok=True)

        for _, row in group.iterrows():
            source_face_path = row["face_path"]

            if os.path.exists(source_face_path):
                new_filename = f"face_{int(row['face_id'])}.jpg"
                target_path = os.path.join(
                    cluster_directory,
                    new_filename,
                )

                shutil.copy(
                    source_face_path,
                    target_path,
                )

    print(f"\nCluster preview images saved to: {preview_directory}")


def create_report(records):
    """Create clustering reports and return the ten most frequent clusters."""

    dataframe = pd.DataFrame(records)
    valid_records = dataframe[dataframe["cluster"] != -1]

    summary = (
        valid_records.groupby("cluster")["source_image"]
        .nunique()
        .reset_index(name="appearance_count")
        .sort_values(
            by="appearance_count",
            ascending=False,
        )
        .head(10)
    )

    all_faces_path = os.path.join(
        OUTPUT_DIR,
        "all_faces.csv",
    )

    top_clusters_path = os.path.join(
        OUTPUT_DIR,
        "top_10_clusters.csv",
    )

    dataframe.to_csv(
        all_faces_path,
        index=False,
    )

    summary.to_csv(
        top_clusters_path,
        index=False,
    )

    print("\nTop 10 face clusters by number of source images:")

    for _, row in summary.iterrows():
        print(
            f"Person/Cluster {int(row['cluster'])}: "
            f"{int(row['appearance_count'])} appearances"
        )

    print(f"\nComplete face report saved to: {all_faces_path}")
    print(f"Top cluster report saved to: {top_clusters_path}")

    return summary


def save_top10_sample_images(records, summary):
    """Save one representative face image for each top-ten cluster."""

    top_10_directory = os.path.join(
        OUTPUT_DIR,
        "top_10_preview",
    )

    if os.path.exists(top_10_directory):
        shutil.rmtree(top_10_directory)

    os.makedirs(top_10_directory, exist_ok=True)

    dataframe = pd.DataFrame(records)

    for rank, row in enumerate(
        summary.itertuples(),
        start=1,
    ):
        cluster_id = int(row.cluster)
        appearance_count = int(row.appearance_count)

        cluster_records = dataframe[
            dataframe["cluster"] == cluster_id
        ]

        if cluster_records.empty:
            continue

        representative_record = cluster_records.iloc[0]
        source_face_path = representative_record["face_path"]

        if os.path.exists(source_face_path):
            new_filename = (
                f"{rank}_cluster_{cluster_id}_"
                f"{appearance_count}_appearances.jpg"
            )

            target_path = os.path.join(
                top_10_directory,
                new_filename,
            )

            shutil.copy(
                source_face_path,
                target_path,
            )

    print(
        "Representative images for the top 10 clusters "
        f"saved to: {top_10_directory}"
    )


def run():
    """Run clustering, reporting, and preview generation."""

    embeddings_path = os.path.join(
        OUTPUT_DIR,
        "embeddings.npy",
    )

    records_path = os.path.join(
        OUTPUT_DIR,
        "valid_records.csv",
    )

    embeddings = np.load(embeddings_path)

    records = pd.read_csv(
        records_path
    ).to_dict("records")

    clustered_records = cluster_faces(
        embeddings,
        records,
    )

    summary = create_report(clustered_records)

    save_cluster_images(clustered_records)

    save_top10_sample_images(
        clustered_records,
        summary,
    )

    print("\n✓ Clustering and report generation completed successfully.")

    return summary


if __name__ == "__main__":
    run()