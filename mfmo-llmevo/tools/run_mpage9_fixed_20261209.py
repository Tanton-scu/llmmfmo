"""MPaGE candidate-boundary recovery with explicit cap and paid-log preservation."""
import argparse,json,os,sys,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/'mfmo-llmevo/mpage9_fixed_adapter'),str(R/'mfmo-llmevo/v4_rf'),str(R/'mfmo-llmevo'),str(R/'prievo_plus_framework'),str(R/'reference_repos/MPaGE'),str(R/'llm_multiobjective_baselines/adapter'),str(R/'multiobjective_baselines/rf_experiments/src')]
import mpage9_fixed_adapter.run_mpage_semo_checkpointed as module
from mpage9_fixed_adapter.checkpoint_state import capture,restore,source_identity
Original=module.MPaGEWithCohortScoring
SOURCE_FILES=[Path(__file__),Path(module.__file__),R/'mfmo-llmevo/mpage9_fixed_adapter/checkpoint_state.py',R/'mfmo-llmevo/mpage9_fixed_adapter/target_only_runtime.py',R/'mfmo-llmevo/mpage9_fixed_adapter/semo_driver.py']
LOADED_SOURCE_HASHES=source_identity(SOURCE_FILES)
class CheckpointFailure(BaseException):pass
class CheckpointMPaGE(Original):
 def _identity(self):
  if source_identity(SOURCE_FILES)!=LOADED_SOURCE_HASHES:raise RuntimeError('MPaGE source changed while process running; checkpoint halted')
  return dict(sources=LOADED_SOURCE_HASHES,run=self.checkpoint_run_identity)
 def save_checkpoint(self):
  try:capture(self,self.cohort_evaluation.run_dir/'evolution_checkpoint.pkl',self._identity())
  except Exception as error:raise CheckpointFailure(str(error)) from error
 def restore_checkpoint(self):
  ev=self.cohort_evaluation;out=ev.run_dir;restore(self,out/'evolution_checkpoint.pkl',self._identity())
  if self._tot_sample_nums>self._max_sample_nums:raise RuntimeError('Requested cap below checkpoint count')
  pending=out/'pending_attempt.json'
  if pending.exists():
   d=json.loads(pending.read_text());cid=d['candidate_id'];code=out/'training_evaluations/mpage_candidates'/cid/'algorithm.py'
   if code.exists() and not any(r['candidate_id']==cid for r in ev.records):
    journal=out/'training_evaluations/training_evaluations.jsonl';rows=[json.loads(x) for x in journal.read_text().splitlines() if x.strip() and json.loads(x).get('algorithm_key')==cid] if journal.exists() else []
    ev.records.append(dict(candidate_id=cid,code=code.read_text(),rows=rows,valid=False,wall_seconds=0,error='Interrupted candidate counted; paid logs retained, no automatic replay',body_sha256='',score=(0.0,1e30)));self._tot_sample_nums+=1;ev._checkpoint()
   # Generation errors may have been journaled after the last atomic state.
   efile=out/'generation_errors.json';disk=json.loads(efile.read_text()) if efile.exists() else []
   if len(disk)>len(ev.generation_errors):
    self._tot_sample_nums+=len(disk)-len(ev.generation_errors);ev.generation_errors=disk
   self.save_checkpoint();pending.unlink()
 def _sample_evaluate_register(self,prompt):
  if self._tot_sample_nums>=self._max_sample_nums:return
  # Yield between candidate attempts whenever a V10 evolution holds the shared lock.
  import fcntl
  priority=R/'mfmo-llmevo/results/v10_evolution_priority.lock'
  priority.parent.mkdir(parents=True,exist_ok=True)
  with priority.open('a') as gate:
   fcntl.flock(gate,fcntl.LOCK_EX)
   fcntl.flock(gate,fcntl.LOCK_UN)
  def ready():
   try:
    with urllib.request.urlopen('http://127.0.0.1:1457/v1/models',timeout=5) as f:return any(x.get('id')=='qwen38-27b-awq-e3a7009' for x in json.load(f)['data'])
   except Exception:return False
  while not ready():time.sleep(15)
  ev=self.cohort_evaluation;out=ev.run_dir;pending=out/'pending_attempt.json';tmp=pending.with_suffix('.tmp');tmp.write_text(json.dumps(dict(before=self._tot_sample_nums,candidate_id=f'candidate-{len(ev.records)+1:04d}',time=time.time()))+'\n');tmp.replace(pending)
  before=self._tot_sample_nums;result=super()._sample_evaluate_register(prompt);errors=ev.generation_errors
  if self._tot_sample_nums==before+1 and errors and errors[-1].get('attempt')==self._tot_sample_nums and 'LLMServiceError' in errors[-1].get('error','') and not ready():
   event=errors.pop();self._tot_sample_nums=before
   with (out/'infrastructure_interruptions.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
   (out/'generation_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
   while not ready():time.sleep(15)
  self.save_checkpoint();pending.unlink(missing_ok=True);return result
 def _thread_init_population(self):
  from llm4ad.method.LLMPFG.eoh import EoHPrompt
  while self._population.generation==0 and self._tot_sample_nums<self._max_sample_nums:
   try:self._sample_evaluate_register(EoHPrompt.get_prompt_i1(self._task_description_str,self._function_to_evolve))
   except Exception:continue
   if self._tot_sample_nums>self._initial_sample_nums_max:break
  if self._tot_sample_nums>=self._max_sample_nums and self._population.generation==0:raise RuntimeError('No population initialized within limit')
module.MPaGEWithCohortScoring=CheckpointMPaGE
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--training-k',required=True,choices=['k2','k3','k5']);p.add_argument('--fold',required=True,type=int,choices=[1,2,3,4]);p.add_argument('--repeat',type=int,default=1);p.add_argument('--runtime',required=True);p.add_argument('--holdout',required=True);p.add_argument('--output-root',required=True);p.add_argument('--llm-config',required=True);p.add_argument('--candidate-limit',type=int,default=100);p.add_argument('--resume',action='store_true');a=p.parse_args()
 if not 1<=a.candidate_limit<=1000:p.error('candidate limit must be in 1..1000')
 module.run_job(a.name,a.training_k,a.repeat,max_samples=a.candidate_limit,fold=a.fold,output_root=a.output_root,llm_config=a.llm_config,runtime_config=a.runtime,holdout_config=a.holdout,resume=a.resume)
