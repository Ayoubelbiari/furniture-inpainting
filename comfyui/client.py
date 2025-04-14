import time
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

    def queue(self, workflow):
        r = requests.post(f"{self.url}/prompt", json={"prompt": workflow}, timeout=60)
        if not r.ok:
            raise RuntimeError(f"workflow rejected: {r.text}")
        return r.json()["prompt_id"]

    def wait(self, prompt_id, timeout):
        end = time.time() + timeout
        while time.time() < end:
            r = requests.get(f"{self.url}/history/{prompt_id}", timeout=60)
            r.raise_for_status()
            job = r.json().get(prompt_id)
            if job:
                if job["status"]["status_str"] != "success":
                    raise RuntimeError(f"generation failed: {job['status']['messages']}")
                return job["outputs"]
            time.sleep(1)
        raise TimeoutError(f"no result after {timeout}s")

    def run(self, workflow, timeout=1800):
        outputs = self.wait(self.queue(workflow), timeout)
        image = outputs["save"]["images"][0]
        r = requests.get(f"{self.url}/view", params=image, timeout=60)
        r.raise_for_status()
        return r.content
