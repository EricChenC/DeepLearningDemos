import requests

url = "https://huggingface.co/datasets/FradSer/OpenSubtitles-en-zh-cn-20m/resolve/41f084d8b7e481d376ecfede6b4ab815272e62ac/OpenSubtitles-en-zh-cn-20m-v1.parquet"

try:
    r = requests.get(url, stream=True, timeout=30)
    print("Status:", r.status_code)
    print("Content-Length:", r.headers.get("Content-Length"))
    print("Final URL:", r.url)
except Exception as e:
    print("Error:", repr(e))
    