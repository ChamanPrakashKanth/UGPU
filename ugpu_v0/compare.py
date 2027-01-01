#!/usr/bin/env python3
"""Matched NVIDIA GPU comparison. No ratios if either backend fails."""
import argparse, re, subprocess, sys
p=argparse.ArgumentParser();p.add_argument('--exe',default='./build-cuda/ugpu_bench');p.add_argument('--opencl-index',default=0,type=int);p.add_argument('--cuda-index',default=0,type=int);p.add_argument('--side',default=384,type=int);p.add_argument('--n',default=1048576,type=int);p.add_argument('--reps',default=15,type=int);a=p.parse_args()
def run(backend,index):
    r=subprocess.run([a.exe,backend,'bench','16',str(index),str(a.side),str(a.n),str(a.reps)],text=True,capture_output=True)
    print(r.stdout,end='');print(r.stderr,end='',file=sys.stderr)
    if r.returncode:return None
    matches=re.findall(r'^(ADD|GEMM).*?sync_ms=([\d.]+) transfer_ms=([\d.]+)',r.stdout,re.M)
    return {name:(float(t),float(e)) for name,t,e in matches} if len(matches)==2 else None
ocl=run('opencl',a.opencl_index);cuda=run('cuda',a.cuda_index)
if ocl is None or cuda is None:sys.exit('BLOCKED: no valid paired GPU measurement')
print('Check BACKEND device names above; both must refer to the same physical NVIDIA GPU.')
for op in ('ADD','GEMM'):
    for i,label in enumerate(('dispatch + sync','transfers + dispatch')):
        t=ocl[op][i];b=cuda[op][i]
        if min(t,b)<=0:print(f'{op} {label}: timing resolution insufficient');continue
        print(f'{op} {label}: CUDA-relative throughput={100*b/t:.2f}%  time ratio={t/b:.3f}x')
