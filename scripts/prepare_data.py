import os, json, urllib.request
import numpy as np, rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

RAW, OUT = "data/usgs_10m_raw.tif", "data/colorado_75km_10m.tif"
os.makedirs("data", exist_ok=True)
if not os.path.exists(RAW):
    api = "https://tnmaccess.nationalmap.gov/api/v1/products?datasets=National%20Elevation%20Dataset%20(NED)%201/3%20arc-second&bbox=-105.7,39.7,-105.6,39.8&prodFormats=GeoTIFF&max=1"
    req = urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"})
    url = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())["items"][0]["downloadURL"]
    urllib.request.urlretrieve(url, RAW)
with rasterio.open(RAW) as src:
    dst_crs = "EPSG:32613"
    tf, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=(10.0, 10.0))
    utm = np.empty((h, w), dtype=np.float32)
    reproject(rasterio.band(src, 1), utm, src_transform=src.transform, src_crs=src.crs, dst_transform=tf, dst_crs=dst_crs, resampling=Resampling.bilinear)
n = 7501; cy, cx = utm.shape[0]//2, utm.shape[1]//2; half = n//2
crop = utm[cy-half:cy-half+n, cx-half:cx-half+n]
ctf = rasterio.windows.transform(rasterio.windows.Window(cx-half, cy-half, n, n), tf)
with rasterio.open(OUT, "w", driver="GTiff", dtype="float32", width=n, height=n, count=1, crs=dst_crs, transform=ctf, tiled=True, compress="deflate") as dst:
    dst.write(crop, 1)
print("OK:", OUT)
