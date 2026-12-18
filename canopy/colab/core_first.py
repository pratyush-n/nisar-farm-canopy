"""Stand-in big/shots.npz made from the old square's saved shots, so the first tests need nothing from NASA."""
import sys
sys.path.insert(0, '/content/w')
from big import *
o = np.load('/content/w/shots.npz')
order = np.argsort(o['year'])
orbit = np.empty(len(order), 'i4')
orbit[order] = np.r_[0, np.cumsum(np.diff(o['year'][order]) > 5e-5)]          # passes are at least an hour apart
lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(o['x'], o['y'])
rh = np.full((len(order), len(RH)), np.nan, 'f4')
rh[:, TOP] = o['rh98']
np.savez(OUT / 'shots.npz', x=o['x'], y=o['y'], lon=lon, lat=lat, year=o['year'], rh=rh, orbit=orbit, sensitivity=o['sensitivity'],
         agbd=np.where(o['agbd_ok'], o['agbd'], np.nan).astype('f4'))
print('passes', orbit.max() + 1, 'shots in each', np.percentile(np.bincount(orbit), [10, 50, 90]))
