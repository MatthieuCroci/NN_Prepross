"""Full-system n6/n8 curves to D=1e-3 using the frozen mixed-size NN.

python3 -m warmstart.mixed_nn.global_threshold_curves --n 6 --workers 2
python3 -m warmstart.mixed_nn.global_threshold_curves --n 8 --workers 2

One checked KMS Lanczos projection per initial density matrix is reused over
time. No spatial patches, full Liouvillian matrix, training or angle search.
The floating-point residual bound is not an interval-arithmetic certificate.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh, expm
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .model import load_model, predict_angles
from .threshold_plot import render
from ..physics import product_density
from ..krylov_patch.backend import build_problem

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT/"runs/mixed_nn_v1/selected.pt"
EXPECTED = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"
TIMES = np.linspace(0.,60.,301)
EPSILON = 1e-3
TRACE_TOLERANCE = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def distances(states, target):
    delta = states-target
    return np.abs(np.linalg.eigvalsh((delta+delta.conj().swapaxes(-1,-2))/2)).sum(axis=-1)/2


def fast_action(problem, value):
    # The checked energy-basis generator is real. Two real GEMMs are cheaper
    # than converting every jump to complex; both sectors are retained.
    if np.iscomplexobj(value):
        return problem.liouvillian_action(value.real)+1j*problem.liouvillian_action(value.imag)
    return problem.liouvillian_action(value)


class StateProjection:
    def __init__(self,problem,initial):
        before=time.perf_counter()
        self.problem=problem
        self.d=2**problem.n
        self.target=np.diag(problem.gibbs_eigenvalues)
        weighted=(initial-self.target)/problem.scale
        if np.max(np.abs(weighted-weighted.conj().T))>1e-9:
            raise ArithmeticError("Initial weighted residual is not Hermitian")
        weighted=(weighted+weighted.conj().T)/2
        if not np.any(weighted.imag): weighted=weighted.real
        vector=weighted.reshape(-1)
        norm=float(np.linalg.norm(vector))
        conversion=np.sqrt(self.d)*float(problem.scale.max())/2
        cap=min(160,self.d*self.d)
        basis=np.empty((self.d*self.d,cap),dtype=vector.dtype)
        basis[:,0]=vector/norm
        alphas,betas=[],[]
        previous=None
        defect_squared=0.
        for index in range(cap):
            q=basis[:,index]
            transformed=problem.scale*q.reshape(self.d,self.d)
            acted=-fast_action(problem,transformed)/problem.scale
            action=acted.reshape(-1)
            work=action.copy()
            if index:work-=betas[-1]*basis[:,index-1]
            alpha=np.vdot(q,work)
            if abs(alpha.imag)>1e-10*max(1.,np.linalg.norm(action)):
                raise ArithmeticError("Non-Hermitian parent projection")
            alpha=float(alpha.real)
            work-=alpha*q
            active=basis[:,:index+1]
            correction=np.zeros_like(work)
            for _ in range(2):
                removed=active@(active.conj().T@work)
                work-=removed
                correction+=removed
            defect_squared+=float(np.vdot(correction,correction).real)
            beta=float(np.linalg.norm(work))
            alphas.append(alpha)
            size=index+1
            breakdown=beta<=64*np.finfo(float).eps*max(1.,np.linalg.norm(action))
            if breakdown or size==cap or (size>=8 and size%4==0):
                projected=np.diag(alphas)
                if size>1:projected+=np.diag(betas,1)+np.diag(betas,-1)
                values,vectors=eigh(projected)
                minimum=float(values[0])
                if minimum < -1e-9*max(1.,np.abs(values).max()):
                    raise ArithmeticError("Parent projection is not positive")
                signs=(-1.)**np.arange(size)
                augmented=np.zeros((size+1,size+1))
                augmented[:size,:size]=-(signs[:,None]*projected*signs[None,:])
                augmented[0,size]=1.
                integral=float(expm(TIMES[-1]*augmented)[size-1,size])
                if integral < -1e-14:raise ArithmeticError("Negative residual integral")
                # For the recurrence defect F, integrate ||exp(-s T)e1||
                # instead of bounding it by one throughout the horizon.
                # Cauchy--Schwarz gives integral(norm) <= sqrt(t*integral(norm^2));
                # the latter integral is exactly available from T's spectrum.
                z=-2*TIMES[-1]*values
                phi=np.ones_like(z)
                np.divide(np.expm1(z),z,out=phi,where=z!=0)
                integrated_squared_norm=TIMES[-1]*float(np.dot(vectors[0]**2,phi))
                integrated_norm_bound=np.sqrt(TIMES[-1]*max(0.,integrated_squared_norm))
                bound=float(conversion*norm*(beta*max(0.,integral)+
                    np.sqrt(defect_squared)*integrated_norm_bound))
                column=vectors@(np.exp(-TIMES[-1]*values)*vectors[0])
                change=np.inf if previous is None else float(conversion*norm*np.linalg.norm(
                    column-np.pad(previous,(0,size-len(previous)))))
                if bound<=TRACE_TOLERANCE and (breakdown or change<=TRACE_TOLERANCE):
                    self.basis=active.copy()
                    self.values,self.vectors,self.norm=values,vectors,norm
                    self.diagnostic={"basis_size":size,"trace_distance_error_bound_estimate":bound,
                        "successive_trace_bound":0. if breakdown and previous is None else change,
                        "bound_horizon":float(TIMES[-1]),"recurrence_defect":float(np.sqrt(defect_squared)),
                        "integrated_projected_norm_bound":float(integrated_norm_bound),
                        "construction_seconds":time.perf_counter()-before,"converged":True}
                    return
                previous=column
            if breakdown:break
            if size<cap:
                betas.append(beta)
                basis[:,size]=work/beta
        raise ArithmeticError(f"State projection failed at {size}: trace bound {bound:g}")

    def states(self,times):
        times=np.atleast_1d(times)
        coeff=self.norm*(self.vectors@(np.exp(-self.values[:,None]*times[None,:])*self.vectors[0,:,None]))
        weighted=(self.basis@coeff).T.reshape(-1,self.d,self.d)
        return self.target+self.problem.scale*weighted


def evaluate_state(index,context):
    before=time.perf_counter()
    problem,folder=context['problem'],context['folder']
    d=2**problem.n
    if context['previous'] is not None:
        rho=context['previous']['initial_states'][index]
    elif index==2:
        rho=np.eye(d)/d
    else:
        rho=product_density(np.column_stack((context['theta'][index],context['phi'][index])))
    initial=problem.energy_vectors.T@rho@problem.energy_vectors
    initial=(initial+initial.conj().T)/2
    if index<3:initial=initial.real
    projector=StateProjection(problem,initial)
    target=np.diag(problem.gibbs_eigenvalues)
    curve=[]
    checks={'trace':0.,'hermiticity':0.,'minimum_eigenvalue':1.}
    for start in range(0,len(TIMES),12):
        states=projector.states(TIMES[start:start+12])
        checks['trace']=max(checks['trace'],float(np.max(np.abs(np.trace(states,axis1=1,axis2=2)-1))))
        checks['hermiticity']=max(checks['hermiticity'],float(np.max(np.abs(states-states.conj().swapaxes(-1,-2)))))
        symmetric=(states+states.conj().swapaxes(-1,-2))/2
        checks['minimum_eigenvalue']=min(checks['minimum_eigenvalue'],float(np.linalg.eigvalsh(symmetric).min()))
        curve.extend(distances(states,target).tolist())
    curve=np.asarray(curve)
    checks['maximum_distance_increase']=float(max(0.,np.diff(curve).max()))
    if curve[-1]>=EPSILON:raise ArithmeticError("Fixed horizon does not contain all crossings")
    def residual(t):return float(distances(projector.states([t]),target)[0]-EPSILON)
    hitting=float(brentq(residual,0.,float(TIMES[-1]),xtol=1e-10,rtol=1e-11))
    checks['threshold_residual']=abs(residual(hitting))
    if context['previous'] is not None:
        mask=TIMES<=20.
        old_indices=np.rint(TIMES[mask]/.05).astype(int)
        checks['previous_curve_max_error']=float(np.max(np.abs(curve[mask]-context['previous']['trace_distances'][index,old_indices])))
    if max([v for k,v in checks.items() if k!='minimum_eigenvalue']+[-checks['minimum_eigenvalue']])>1e-7:
        raise ArithmeticError(f"Physical checks failed: {checks}")
    # These four preparations will also be replayed by a direct GKLS solver.
    if index<4:
        audit_times=np.unique([4.,20.,max(0.,hitting-1e-3),hitting,hitting+1e-3])
        audit_states=projector.states(audit_times)
    else:audit_times,audit_states=np.array([]),np.array([])
    np.savez_compressed(folder/'states'/f'{index:03d}.npz',curve=curve,hitting_time=hitting,
                        audit_times=audit_times,audit_states=audit_states)
    record={'index':index,'hitting_time':hitting,'projection':projector.diagnostic,
            'checks':checks,'wall_seconds':time.perf_counter()-before,
            'evaluator_source_sha256':context.get('source_sha256',sha(__file__))}
    write(folder/'states'/f'{index:03d}.json',record)
    return record


def audit(context,hitting):
    before=time.perf_counter()
    problem=context['problem'];d=2**problem.n
    target=np.diag(problem.gibbs_eigenvalues)
    # Keep the original complex jump phases and coherent correction. This
    # independently evaluates the GKLS equation, without real-sector rephasing
    # or the KMS parent/Lanczos construction used by the production evaluator.
    jumps=problem.jumps
    adjoints=jumps.conj().swapaxes(-1,-2)
    square=np.sum(adjoints@jumps,axis=0)
    def action(t,flat):
        rho=flat.reshape(d,d)
        derivative=-1j*(problem.coherent@rho-rho@problem.coherent)
        derivative+=np.sum(jumps@rho@adjoints,axis=0)-(square@rho+rho@square)/2
        return ((derivative+derivative.conj().T)/2).reshape(-1)
    def replay(index):
        if context['previous'] is not None:rho=context['previous']['initial_states'][index]
        elif index==2:rho=np.eye(d)/d
        else:rho=product_density(np.column_stack((context['theta'][index],context['phi'][index])))
        initial=problem.energy_vectors.T@rho@problem.energy_vectors
        initial=(initial+initial.conj().T)/2
        with np.load(context['folder']/'states'/f'{index:03d}.npz') as saved:
            times=saved['audit_times'];reference=saved['audit_states']
        solved=solve_ivp(action,(0.,float(times[-1])),initial.reshape(-1),t_eval=times,
                         method='DOP853',rtol=2e-12,atol=2e-14)
        if not solved.success:raise ArithmeticError(solved.message)
        states=solved.y.T.reshape(-1,d,d)
        error=float(np.max(np.abs(states-reference)))
        actual=distances(states,target)
        at=int(np.flatnonzero(times==hitting[index])[0])
        threshold=abs(float(actual[at])-EPSILON)
        if error>1e-8 or threshold>1e-8 or not (actual[at-1]>EPSILON and actual[at+1]<EPSILON):
            raise ArithmeticError(f"Direct GKLS cross-check failed: {error}, {threshold}")
        record={'index':index,'max_density_entry_error':error,
            'threshold_residual':threshold,'before_after_bracket_passed':True,'rhs_calls':solved.nfev}
        print(f"n{problem.n}: direct audit {index+1}/4 passed",flush=True)
        return record
    with ThreadPoolExecutor(max_workers=context.get('workers',2)) as pool:
        records=list(pool.map(replay,range(4)))
    return {'status':'passed','states':records,'wall_seconds':time.perf_counter()-before}


def run(n,workers,resume=False):
    import torch
    torch.set_num_threads(1)
    started=time.perf_counter()
    folder=ROOT/f'results/mixed_nn_n{n}_threshold_v1'
    protocol_path=folder/'protocol.json'
    if folder.exists() and not resume:raise FileExistsError(f"Use --resume for {folder}")
    if (folder/'summary.json').exists():raise FileExistsError("Completed experiment is protected")
    assert sha(CHECKPOINT)==EXPECTED
    model,_=load_model(CHECKPOINT)
    p={'hx':.6,'hz_sites':[.2]*n,'beta':.75,'J':1.}
    theta=np.zeros((67,n));phi=np.zeros_like(theta)
    theta[0]=predict_angles(model,np.asarray([[p['hx'],*p['hz_sites']]]))[0]
    previous,previous_hash=None,None
    if n==6:
        source=ROOT/'results/mixed_nn_n6_convergence_v1/curves.npz'
        previous_hash=sha(source)
        with np.load(source) as data:previous={k:data[k].copy() for k in data.files}
        np.testing.assert_allclose(theta[0],previous['nn_angles'],rtol=0,atol=1e-12)
        theta[3:],phi[3:]=previous['random_theta'],previous['random_phi']
    else:
        rng=np.random.default_rng(2026111408)
        theta[3:]=np.arccos(rng.uniform(-1,1,(64,n)))
        phi[3:]=rng.uniform(0,2*np.pi,(64,n))
    protocol={'n':n,'parameters':p,'epsilon':EPSILON,'random_count':64,'random_seed':2026111400+n,
        'random_distribution':'Independent uniform Bloch sphere per site',
        'checkpoint_sha256':EXPECTED,'source_sha256':sha(__file__),'previous_n6_curve_sha256':previous_hash,
        'preparations':'Reuse exact earlier n6 states; fixed-seed new n8 product states, no selection',
        'state_order':['nn','zero','mixed']+[f'random_{i:03d}' for i in range(64)],
        'times':TIMES.tolist(),'projection_trace_bound_tolerance':TRACE_TOLERANCE,'max_basis':160,
        'rate_normalization':'per_site_xyz_over_sqrt3','retraining':False,'patch_approximation':False,
        'full_liouvillian_constructed':False,
        'bound_note':'Floating-point residual bound with reorthogonalization defect, converted using D<=sqrt(d)*Frobenius/2; not interval arithmetic',
        'audit':'Direct complex GKLS integration for NN, zero, mixed and first random; compare n6 curves with previous solver'}
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())!=protocol:raise ArithmeticError('Resume protocol mismatch')
    else:
        (folder/'states').mkdir(parents=True)
        write(protocol_path,protocol)
        np.savez_compressed(folder/'preparations.npz',theta=theta,phi=phi)
    problem=build_problem(**p)
    context={'problem':problem,'folder':folder,'previous':previous,'theta':theta,'phi':phi,
             'source_sha256':protocol['source_sha256'],'workers':workers}
    pending=[i for i in range(67) if not (folder/'states'/f'{i:03d}.json').exists()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(evaluate_state,i,context):i for i in pending}
        completed=67-len(pending)
        for future in as_completed(futures):
            record=future.result();completed+=1
            if record['index']<3 or completed%8==0 or completed==67:
                print(f"n{n}: {completed}/67 done; state {record['index']} t={record['hitting_time']:.6f}; "
                      f"basis {record['projection']['basis_size']}; {record['wall_seconds']:.1f}s",flush=True)
    curves=[];hitting=[];records=[]
    for i in range(67):
        with np.load(folder/'states'/f'{i:03d}.npz') as data:
            curves.append(data['curve']);hitting.append(float(data['hitting_time']))
        records.append(json.loads((folder/'states'/f'{i:03d}.json').read_text()))
    curves,hitting=np.asarray(curves),np.asarray(hitting)
    replay=audit(context,hitting)
    assert sha(CHECKPOINT)==EXPECTED
    if n==6:assert sha(ROOT/'results/mixed_nn_n6_convergence_v1/curves.npz')==previous_hash
    np.savez_compressed(folder/'curves.npz',times=TIMES,trace_distances=curves,hitting_times=hitting,
                        nn_angles=theta[0],random_theta=theta[3:],random_phi=phi[3:])
    summary={'status':'completed','n':n,'epsilon':EPSILON,'parameters':p,
        'hitting_times':{'nn':float(hitting[0]),'zero':float(hitting[1]),'mixed':float(hitting[2]),
            'random_median':float(np.median(hitting[3:])),'random_min':float(hitting[3:].min()),
            'random_max':float(hitting[3:].max()),'random_q05_q95':np.quantile(hitting[3:],[.05,.95]).tolist()},
        'nn_faster_than_random_count':int(np.sum(hitting[0]<hitting[3:])),
        'all_states_crossed_threshold':bool(np.all(curves[:,-1]<EPSILON)),
        'maximum_trace_error_bound':max(r['projection']['trace_distance_error_bound_estimate'] for r in records),
        'maximum_basis_size':max(r['projection']['basis_size'] for r in records),
        'direct_integration_audit':replay,'wall_seconds_current_invocation':time.perf_counter()-started,
        'weights_unchanged':True,'old_n6_data_unchanged':n==6,'state_records':records}
    write(folder/'summary.json',summary)
    render(folder)
    print(json.dumps({k:summary[k] for k in ['n','hitting_times','nn_faster_than_random_count','wall_seconds_current_invocation']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n',type=int,choices=[6,8],required=True)
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    run(args.n,args.workers,args.resume)
