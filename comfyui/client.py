import uuid

import requests


class ComfyClient:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def upload(self, data):
        files = {"image": (f"{uuid.uuid4().hex}.png", data, "image/png")}
        r = requests.post(f"{self.url}/upload/image", files=files, timeout=60)
        r.raise_for_status()
        return r.json()["name"]
