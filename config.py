import os
import urllib3

# Default data source.
# These URLs can be replaced with another compatible news website.
BASE_URL = "https://balikesir.edu.tr"
NEWS_URL = "https://balikesir.edu.tr/haberler"

# Generated directories
IMAGE_DIR = "images"
FACE_DIR = "faces"
OUTPUT_DIR = "outputs"

# Target period in YYYYMM format
TARGET_YEAR_MONTH = "202605"

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(FACE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)