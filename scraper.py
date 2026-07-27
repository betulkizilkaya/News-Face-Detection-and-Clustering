import os
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import BASE_URL, NEWS_URL, OUTPUT_DIR, TARGET_YEAR_MONTH


def get_soup(url: str) -> BeautifulSoup:
    """Fetch a web page and return its parsed HTML content."""
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
        verify=False,
    )
    response.raise_for_status()

    return BeautifulSoup(response.text, "html.parser")


def get_target_news_links() -> list[str]:
    """Collect news article links matching the configured target period."""
    links: list[str] = []

    for page in range(1, 50):
        page_url = f"{NEWS_URL}?page={page}"
        soup = get_soup(page_url)

        print(f"Scanning page {page}...")
        page_found_target_news = False

        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            title = anchor.get_text(" ", strip=True)
            full_url = urljoin(BASE_URL, href)

            if "/haberler/" in full_url and TARGET_YEAR_MONTH in full_url:
                links.append(full_url)
                page_found_target_news = True

                print(f"✓ Target-period news article found: {title}")

        if links and not page_found_target_news:
            print("No additional target-period articles were found. Scanning stopped.")
            break

    unique_links = list(dict.fromkeys(links))

    return unique_links


def run() -> list[str]:
    """Run the news link collection process and save the results."""
    links = get_target_news_links()

    output_path = os.path.join(OUTPUT_DIR, "news_links.csv")

    pd.DataFrame({"news_url": links}).to_csv(
        output_path,
        index=False,
    )

    print(f"\n✓ A total of {len(links)} news article links were saved.")
    print(f"✓ Output file: {output_path}")

    return links


if __name__ == "__main__":
    run()