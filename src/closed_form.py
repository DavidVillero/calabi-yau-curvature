import numpy as np, pickle
from scipy.special import hyp2f1
from periods import omega_norm, sphere_period
psis = np.array([0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.99])
F0 = lambda w: hyp2f1(1/8,1/8,1/2,1-w)
F1 = lambda w: hyp2f1(5/8,5/8,3/2,1-w)
pi_formula = lambda psi: np.pi/(4*np.sqrt(2))*np.sqrt(1-psi**4)*F0(psi**4)*F1(psi**4)
per = np.array([abs(sphere_period(p, nth=64, nph=128)[0]) for p in psis])
print('vanishing period: numeric / formula')
for p, a in zip(psis, per): print(f'  {p:.2f}  {a:.8f}  {pi_formula(p):.8f}  ratio {a/pi_formula(p):.8f}')
W = []; dW = []
for p in psis:
    v = [omega_norm(p, n_lines=240000, seed=s) for s in range(2)]
    W.append(np.mean([x[0] for x in v])); dW.append(v[0][1]/np.sqrt(2))
W = np.array(W); dW = np.array(dW)
w = psis**4
A = np.stack([F0(w)**4, (1-w)*F0(w)**2*F1(w)**2, (1-w)**2*F1(w)**4], 1)
coef, *_ = np.linalg.lstsq(A/dW[:,None], W/dW, rcond=None)
print('W fit coefficients a,b,c:', coef, ' a/pi^2=', coef[0]/np.pi**2, 'b/pi^2=', coef[1]/np.pi**2, 'c/pi^2=', coef[2]/np.pi**2)
print('W: numeric, fit, (num-fit)/err')
for p, x, e, y in zip(psis, W, dW, A@coef): print(f'  {p:.2f}  {x:.4f} +/- {e:.4f}   {y:.4f}   {(x-y)/e:+.1f}')
pickle.dump(dict(psis=psis, per=per, W=W, dW=dW, coef=coef), open('periods.pkl','wb'))
