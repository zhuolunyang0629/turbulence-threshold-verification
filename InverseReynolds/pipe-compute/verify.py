"""Independent replay of the finite profiles' weighted residual certificates.

Runs on a clean checkout, with no floating-point proposal solver or cache.
This does not check the separate pipe inverse or the Newton argument.
"""
from pathlib import Path
import argparse
import hashlib
from pipe_compare import compare_files
from pipe_metrics import metric
from pipe_balance import file_data,evaluate,check,Q

DIRECTORY=Path(__file__).resolve().parent/'profiles'
HASHES={
    'dyadic16.npz':'752f2a6cad442b98869f12993e257dd4394d399f427cf783b75e8d5b866a39ce',
    'tangent16.npz':'9ca4db8fa8cc0b8150f06905fe8b0748308f5ab31b4172ed67d65e0f02c0f9b3',
    'int34.npz':'192e3c7c9523485f4212ff5e8fe92b93b436b14daf5facc0d964699d9c4e4ca5',
}
D=Q('2.01e-18')
D_RESPONSE=Q('3.67e-8')
OP=Q('5.69e-8')
COLUMN=Q('1.12e-8')
X_W=Q('6.686')
TRANSFER=Q('4.29e-7')

def validated(directory,name):
    path=directory/name
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    check(digest==HASHES[name],name+' profile mismatch')
    print('Input',name,digest,flush=True)
    return path

def inside(bounds,key,low,high):
    a,b=bounds[key]
    check(Q(str(low))<a<=b<Q(str(high)),key+' bracket')

def run(directory,part,workers,verbose):
    all_checks=part=='all'
    if all_checks or part in ('comparison','response'):
        low=validated(directory,'dyadic16.npz')
    if all_checks or part=='response':
        tangent=validated(directory,'tangent16.npz')
    if all_checks or part in ('comparison','metrics','residual'):
        profile=validated(directory,'int34.npz')
    if all_checks or part=='response':
        w=metric(tangent,response=True,verbose=verbose)
        inside(w,'X',6,X_W)
        inside(w,'phase','-1.02357e-5','-1.02356e-5')
        defect=evaluate(*file_data(low,tangent),workers=workers,verbose=verbose).summary()[-1]
        check(defect<D_RESPONSE,'response defect')
        print('PASS response bounds',flush=True)
    if all_checks or part=='comparison':
        eta,eta_s=compare_files(profile,low,verbose=verbose)
        check(eta<OP and eta_s<COLUMN,'operator perturbation')
        print('PASS operator comparison',flush=True)
    if all_checks or part=='metrics':
        result=metric(profile,verbose=verbose)
        check(result['phase']==(0,0),'phase pin')
        inside(result,'wave',-6,-5)
        inside(result,'streak',-50,-49)
        inside(result,'X',224,225)
        inside(result,'s','-.022','-.021')
        inside(result,'outer',125,126)
        inside(result,'alpha','.3241448511707','.3241448511708')
        inside(result,'lambda','368.7160795617','368.7160795618')
        inside(result,'A','2704.2303954185','2704.2303954187')
        inside(result,'B','62882.24341074','62882.24341076')
        print('PASS trial norms and harmonic witnesses',flush=True)
    if all_checks or part=='residual':
        bound=evaluate(*file_data(profile),workers=workers,verbose=verbose).summary()[-1]
        check(bound<D,'nonlinear residual')
        print('PASS nonlinear residual below',D,flush=True)
    if all_checks:
        check(D_RESPONSE+OP*X_W+COLUMN<TRANSFER,'speed-column transfer')
        print('PASS speed response for the refined operator below',TRANSFER,flush=True)
        print('All listed profile checks passed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,default=DIRECTORY)
    p.add_argument('--part',choices=('all','response','comparison','metrics','residual'),default='all')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--verbose',action='store_true')
    a=p.parse_args()
    run(a.directory,a.part,a.workers,a.verbose)
