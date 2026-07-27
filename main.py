from cluster_report import run as run_cluster_report
from downloader import run as run_downloader
from embedding_extractor import run as run_embedding_extractor
from face_detector import run as run_face_detector
from scraper import run as run_scraper


def main():
    """Run the complete news face detection and clustering pipeline."""

    print("1. Collecting news article links for the target period...")
    run_scraper()

    print("\n2. Downloading images from news articles...")
    run_downloader()

    print("\n3. Detecting and cropping faces from the downloaded images...")
    print(
        "Note: This step may take a long time. "
        "If the number of files in the faces directory is increasing, "
        "the face detection process is running correctly."
    )
    run_face_detector()

    print("\n4. Extracting FaceNet embedding vectors...")
    run_embedding_extractor()

    print(
        "\n5. Applying DBSCAN clustering with "
        "cosine and Euclidean distance..."
    )
    run_cluster_report()

    print("\n✓ The complete pipeline finished successfully.")

    print("\nGenerated outputs:")
    print("- outputs/news_links.csv")
    print("- outputs/image_paths.csv")
    print("- outputs/face_records.csv")
    print("- outputs/valid_records.csv")
    print("- outputs/embeddings.npy")
    print("- outputs/all_faces.csv")
    print("- outputs/metric_comparison.csv")
    print("- outputs/top_10_clusters.csv")
    print("- outputs/cluster_preview/")
    print("- outputs/top_10_preview/")


if __name__ == "__main__":
    main()