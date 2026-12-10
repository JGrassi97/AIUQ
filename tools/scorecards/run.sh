set -e
cd "$(dirname "$0")"
uv run -q --with matplotlib --with cartopy --with scipy --with shapely --with pyproj --with pyyaml python build.py metrics/aifs-ens-1.0__era5.json metrics/aifs-ens-1.0__ec-earth3.json
for s in aifs-ens-1.0__era5 aifs-ens-1.0__ec-earth3; do "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=8000 --print-to-pdf=$s.pdf "file://$PWD/scorecard_$s.html" 2>/dev/null; done
uv run -q --with pymupdf --with pillow python - <<'PY'
import pymupdf
from PIL import Image
for s in ['aifs-ens-1.0__era5','aifs-ens-1.0__ec-earth3']:
    d=pymupdf.open(s+'.pdf');ims=[]
    for i,p in enumerate(d): p.get_pixmap(dpi=110).save(f'pv_{s}_{i+1}.png');ims.append(Image.open(f'pv_{s}_{i+1}.png'))
    print(s,d.page_count)
PY
ls -la *.pdf
