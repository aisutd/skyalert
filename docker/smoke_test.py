"""Check the built frontend, API proxy, model assets and saved flood results."""
import json
import urllib.request


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:8080" + path, timeout=20) as response:
        return response.headers.get_content_type(), response.read()


if __name__ == "__main__":
    mime, body = get("/")
    assert mime == "text/html" and b'<div id="root">' in body
    assert json.loads(get("/api/health")[1]) == {"status": "ok"}
    status = json.loads(get("/api/model-status")[1])
    assert status["ready"], status
    floods = json.loads(get("/api/flood-detection")[1])
    assert floods["status"] == "ok" and floods["examples"], floods
    sample = floods["examples"][0]["id"]
    result = json.loads(get(f"/api/flood-detection/{sample}/flood.geojson")[1])
    assert result["type"] == "FeatureCollection", result
    print("PASS: frontend, API proxy, spread model assets and flood GeoJSON")
