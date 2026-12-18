import os,sys
sys.path.insert(0,'/content/w')
import requests; from net import *
for k in ('GEDI L4C','GEDI L2B'):
    r=requests.get('https://cmr.earthdata.nasa.gov/search/collections.json',params={'keyword':k,'page_size':30},timeout=40).json()['feed']['entry']; print([(e['short_name'],e['version_id']) for e in r],flush=True)
for name,v in (('GEDI02_B','003'),('GEDI02_B','002'),('GEDI_L4C_WSCI_2338',None),('GEDI_L4C_WSCI_V3',None)):
    L=laser_files(name,v); print(name,v,len(L),flush=True)
    if L:
        f=h5py.File(Remote(L[-1]['url'],block=1<<20),'r'); b=[k for k in f if k.startswith('BEAM')][0]; print(b,[(k,getattr(f[b][k],'shape','group')) for k in f[b]],flush=True)
