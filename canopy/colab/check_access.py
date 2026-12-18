"""Which NASA servers answer, and with what, for one file of each product. Prints no login or signed link."""
import re
import sys
sys.path.insert(0, '/content/w')
from net import *
for p in (('GEDI02_A', '003'), ('GEDI02_B', '003'), ('GEDI_L4A_AGB_Density_V3_2508', None), ('GEDI_L4C_WSCI_V3_2520', None)):
    for i in (3, 90):
        u = laser_files(*p)[i]['url']
        s = Earthdata()
        r = s.get(u, headers={'Range': 'bytes=0-7'}, timeout=60, stream=True)
        host = lambda q: requests.utils.urlparse(q).hostname
        print(p[0], i, r.status_code, host(r.url), [(h.status_code, host(h.url)) for h in r.history], {k: v for k, v in r.headers.items() if k.lower() in ('retry-after', 'x-cache')},
              '' if r.status_code < 400 else re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', next(r.iter_content(1500)).decode('utf8', 'ignore')))[:260], flush=True)
        r.close()
