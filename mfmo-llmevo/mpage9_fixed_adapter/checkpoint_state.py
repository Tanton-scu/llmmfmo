"""Trusted local, atomic per-candidate MPaGE state (never load untrusted pickle)."""
import hashlib,os,pickle,random,tempfile,time
from pathlib import Path
import numpy as np

def source_identity(paths):
 return {str(Path(p).resolve()):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}

def capture(method,path,identity):
 """Save population, pending generation, training rows, scores, counters and RNG."""
 pop=method._population;ev=method.cohort_evaluation
 state=dict(version=1,identity=identity,sample_count=method._tot_sample_nums,generation=pop._generation,population=pop._population,next_population=pop._next_gen_pop,records=ev.records,func_refs=ev.func_refs,generation_errors=ev.generation_errors,python_rng=random.getstate(),numpy_rng=np.random.get_state(),saved_at=time.time())
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix='.checkpoint-',dir=path.parent)
 try:
  with os.fdopen(fd,'wb') as f:pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
 return state

def restore(method,path,identity):
 path=Path(path)
 with path.open('rb') as f:s=pickle.load(f) # trusted project-owned checkpoints only
 if s.get('version')!=1 or s.get('identity')!=identity:raise RuntimeError('MPaGE checkpoint/source identity mismatch')
 pop=method._population;pop._generation=s['generation'];pop._population=s['population'];pop._next_gen_pop=s['next_population'];ev=method.cohort_evaluation;ev.records=s['records'];ev.func_refs=s['func_refs'];ev.generation_errors=s['generation_errors'];method._tot_sample_nums=s['sample_count'];method._resume_mode=pop._generation>0;random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng']);return s
