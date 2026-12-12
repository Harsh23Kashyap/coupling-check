"""Frozen public-domain construction, mechanisms and finite-support reconstruction."""
import math
import numpy as np
from scipy.optimize import minimize
GRID=np.array([.125,.375,.625,.875])
SUPPORT=np.array([(a,b,c) for a in GRID for b in GRID for c in [0,1]],float)
RHOS=[-.8,0,.8]
METHODS=['additive','product','mixed']
NS=[128,512,2048]
EPS=[.3,1,None]
RIDGE=1e-6

def population(rho):
    h=np.sign(SUPPORT[:,0]-.5)*np.sign(SUPPORT[:,1]-.5)
    return (1+rho*h*(2*SUPPORT[:,2]-1))/32

def frequencies(seed):
    return np.random.default_rng(700000+seed).normal(size=(64,2))/.25,np.random.default_rng(800000+seed).normal(size=(16,2))/.25

def rff(x,w,dim):
    a=x@w[:dim//2].T
    return np.concatenate([np.cos(a),np.sin(a)],axis=1)*math.sqrt(2/dim)

def features(x,seed,method):
    w,v=frequencies(seed);num=x[:,:2];cat=np.eye(2)[x[:,2].astype(int)]
    def add(d):return np.concatenate([math.sqrt(2/3)*rff(num,w,d-2),math.sqrt(1/3)*cat],axis=1)
    def prod(d,freq):return (rff(num,freq,d//2)[:,:,None]*cat[:,None,:]).reshape(-1,d)
    if method=='additive':return add(128)
    if method=='product':return prod(128,w)
    if method=='mixed':return np.concatenate([add(64),prod(64,v)],axis=1)/math.sqrt(2)
    raise ValueError(method)

def multiplier(eps):return math.sqrt(2*math.log(1.25/1e-6))/eps if eps is not None else 0.

def cohort(n,rho_index,seed):
    ids=np.random.default_rng(20261212+10000*seed+100*n+rho_index).choice(32,size=n,p=population(RHOS[rho_index]))
    empirical=np.bincount(ids,minlength=32)/n
    z=np.random.default_rng(900000+10000*seed+100*n+rho_index).normal(size=128)
    zh=np.random.default_rng(950000+10000*seed+100*n+rho_index).normal(size=32)
    return ids,empirical,z,zh

def simplex(v):
    u=np.sort(v)[::-1];css=np.cumsum(u)-1;idx=np.flatnonzero(u-css/(np.arange(len(u))+1)>0)[-1]
    return np.maximum(v-css[idx]/(idx+1),0)

def reconstruct(F,target):
    gram=F@F.T;linear=F@target
    def fun(q):return float(q@gram@q-2*q@linear+target@target+RIDGE*(q@q))
    def jac(q):return 2*(gram@q-linear+RIDGE*q)
    fit=minimize(fun,np.full(32,1/32),jac=jac,method='SLSQP',bounds=[(0,None)]*32,constraints={'type':'eq','fun':lambda q:q.sum()-1,'jac':lambda q:np.ones(32)},options={'ftol':1e-12,'maxiter':2000})
    return fit.x,{'success':bool(fit.success),'status':int(fit.status),'message':fit.message,'iterations':int(fit.nit),'objective':float(fun(fit.x)),'gradient':jac(fit.x).tolist()}

def metrics(q,p):
    q3=q.reshape(4,4,2);p3=p.reshape(4,4,2)
    parity=np.sign(SUPPORT[:,0]-.5)*np.sign(SUPPORT[:,1]-.5)*(2*SUPPORT[:,2]-1)
    choice=(q3[:,:,1]>q3[:,:,0]).astype(int)
    acc=sum(p3[i,j,choice[i,j]] for i in range(4) for j in range(4))
    return {
        'tv':float(abs(q-p).sum()/2),
        'numeric_marginal_tv':float(abs(q3.sum(2)-p3.sum(2)).sum()/2),
        'categorical_marginal_tv':float(abs(q3.sum((0,1))-p3.sum((0,1))).sum()/2),
        'coupling':float(q@parity),
        'coupling_abs_error':float(abs((q-p)@parity)),
        'population_rule_accuracy':float(acc)
    }
