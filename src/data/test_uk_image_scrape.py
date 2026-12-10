"""Try up to 100 UK listings and record their primary image URLs."""
import argparse
import csv
import itertools
import re
import time
from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from src.data.preprocess import MAPPING_PATH

BASE = "https://www.amazon.co.uk"
HOSTS = {"m.media-amazon.com", "images-na.ssl-images-amazon.com"}


class ProductImageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.landing_image = None
        self.og_image = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("id") == "landingImage":
            self.landing_image = attrs.get("data-old-hires") or attrs.get("src")
        if tag == "meta" and attrs.get("property") == "og:image":
            self.og_image = attrs.get("content")


def lookup(session, url, asin):
    with session.get(url, timeout=20) as response:
        if response.status_code in (401, 403, 429, 503):
            return "", f"blocked_http_{response.status_code}", True
        if response.status_code != 200:
            return "", f"http_{response.status_code}", False
        html = response.text
        if re.search(r'<form[^>]*validateCaptcha|id="captchacharacters"', html, re.I):
            return "", "captcha", True
        final_url = urlparse(response.url)
        returned_asin = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:/|$)", final_url.path)
        if final_url.hostname != "www.amazon.co.uk" or not returned_asin or returned_asin[1] != asin:
            return "", "redirected_listing", False

        parser = ProductImageParser()
        parser.feed(html)
        for image in (parser.landing_image, parser.og_image):
            parsed = urlparse(image or "")
            if parsed.scheme == "https" and parsed.hostname in HOSTS:
                return image, "found", False
        return "", "no_image", False


def main():
    args = argparse.ArgumentParser(description=__doc__).parse_args()
    directory = MAPPING_PATH.parent
    output = directory / "uk_amazon_image_pilot.csv"
    with (directory / "uk_missing_image_asins.csv").open(encoding="utf-8-sig", newline="") as f:
        products = list(itertools.islice(csv.DictReader(f), 100))

    with requests.Session() as session:
        robots = session.get(f"{BASE}/robots.txt", timeout=20)
        robots.raise_for_status()
        rules = RobotFileParser()
        rules.parse(robots.text.splitlines())

        with output.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["asin", "title", "product_url", "image_url", "status"])
            attempted = found = 0
            stop_reason = None
            for row in products:
                asin = row["asin"]
                url = f"{BASE}/dp/{asin}"
                if stop_reason:
                    image, status = "", f"skipped_after_{stop_reason}"
                elif not rules.can_fetch("*", url):
                    image, status = "", "robots_disallowed"
                else:
                    if attempted:
                        time.sleep(2)
                    attempted += 1
                    try:
                        image, status, stop = lookup(session, url, asin)
                    except requests.RequestException:
                        image, status, stop = "", "request_failed", True
                    found += bool(image)
                    if stop:
                        stop_reason = status
                writer.writerow([asin, row["title"], url, image, status])
                f.flush()

    print(f"Selected {len(products)} | attempted {attempted} | found {found}")
    if stop_reason:
        print(f"Stopped requests: {stop_reason}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
