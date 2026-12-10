import numpy as np, pickle, time
from special import *
t=time.time()
Ms = group()
pts = candidate_points(Ms)
print('candidates', len(pts), '%.1fs'%(time.time()-t))
orbs = orbits(pts, Ms)
info = []
for members in orbs:
    p = pts[members[0]]
    hol, anti = stabiliser(p, Ms)
    d = tangent_fixed_dim(p, hol, anti)
    orbit_size = 3072 // (len(hol) + len(anti))
    info.append(dict(p=p, stab_h=len(hol), stab_a=len(anti), orbit=orbit_size, fixdim=d))
info.sort(key=lambda x: -(x['stab_h']+x['stab_a']))
np.set_printoptions(precision=4, suppress=True)
for x in info:
    print(f"|Stab|={x['stab_h']:3d}+{x['stab_a']:3d}  orbit={x['orbit']:4d}  fixed dim T_p = {x['fixdim']}  rep = {np.round(x['p'],4)}")
pickle.dump(info, open('special_points.pkl','wb'))
