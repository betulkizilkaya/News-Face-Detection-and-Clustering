import hashlib
import os
from urllib.parse import urljoin

import pandas as pd
import requests

from config import IMAGE_DIR, OUTPUT_DIR
from scraper import get_soup


def download_images_from_news(news_links):
    """Download valid and unique images from news articles."""

    image_paths = []
    seen_hashes = set()

    for news_index, news_url in enumerate(news_links, start=1):
        try:
            print(f"\n[{news_index}/{len(news_links)}] Opening news article: {news_url}")

            soup = get_soup(news_url)

            content_area = (
                soup.find("article")
                or soup.find("main")
                or soup.find("div", class_="content")
                or soup.find("div", class_="haber-detay")
                or soup.find("div", class_="news-detail")
                or soup
            )

            images = content_area.find_all("img")

            print(f"Number of images found in the article content: {len(images)}")

            downloaded_from_article = 0

            for image_index, image in enumerate(images, start=1):
                source = image.get("src") or image.get("data-src")

                if not source:
                    continue

                image_url = urljoin(news_url, source)

                if not image_url.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".webp")
                ):
                    continue

                lower_image_url = image_url.lower()

                excluded_keywords = [
                    "logo",
                    "icon",
                    "favicon",
                    "facebook",
                    "instagram",
                    "youtube",
                    "linkedin",
                ]

                if any(
                    keyword in lower_image_url
                    for keyword in excluded_keywords
                ):
                    continue

                filename = (
                    f"news_{news_index}_image_{image_index}.jpg"
                )

                image_path = os.path.join(
                    IMAGE_DIR,
                    filename,
                )

                response = requests.get(
                    image_url,
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=20,
                    verify=False,
                )

                if response.status_code == 200 and len(response.content) > 1000:
                    image_hash = hashlib.md5(
                        response.content
                    ).hexdigest()

                    if image_hash in seen_hashes:
                        print(
                            "✗ The image was skipped because "
                            "it had already been downloaded."
                        )
                        continue

                    seen_hashes.add(image_hash)

                    with open(image_path, "wb") as file:
                        file.write(response.content)

                    image_paths.append(image_path)
                    downloaded_from_article += 1

                    print(f"✓ News image downloaded: {image_path}")

            print(
                "✓ Number of images downloaded from this article: "
                f"{downloaded_from_article}"
            )

        except Exception as error:
            print(
                f"✗ The news article could not be processed: "
                f"{news_url} | Error: {error}"
            )

    return image_paths


def run():
    """Read news links, download images, and save their paths."""

    news_links_path = os.path.join(
        OUTPUT_DIR,
        "news_links.csv",
    )

    news_links = pd.read_csv(
        news_links_path
    )["news_url"].tolist()

    image_paths = download_images_from_news(news_links)

    output_path = os.path.join(
        OUTPUT_DIR,
        "image_paths.csv",
    )

    pd.DataFrame(
        {"image_path": image_paths}
    ).to_csv(
        output_path,
        index=False,
    )

    print(f"\n✓ A total of {len(image_paths)} images were saved.")
    print(f"✓ Image path report saved to: {output_path}")

    return image_paths


if __name__ == "__main__":
    run()