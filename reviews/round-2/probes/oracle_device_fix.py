import sys, numpy as np
from triage_kit.eval.oracle import oracle_scores, _max_in_window, HOUR
from triage_kit.eval.metrics import average_precision
from triage_kit.generator import GeneratorConfig, generate
from triage_kit.schema import group_events
def fixed(ae):
    seen=set(); t=0
    for i,e in enumerate(ae.events):
        if e.type=="login" and seen and e.device_id not in seen and any(x.type in("payout_change","profile_update") and x.ts-e.ts<HOUR for x in ae.events[i+1:i+12]): t=1
        if e.type!="login_fail": seen.add(e.device_id)
    return _max_in_window([e.ts for e in ae.events if e.type=="login_fail"],HOUR)+10*t
seed=int(sys.argv[1]); g=generate(GeneratorConfig(seed=seed,s=0.5)); d=group_events(g.accounts,g.events)
f=np.array([r["family"] for r in g.labels]); m=(f=="ato")|(f=="benign"); y=(f[m]=="ato").astype(int)
o=oracle_scores("ato",d,g.meta)[m]; n=np.array([fixed(a) for a in d])[m]
print("seed",seed,"ATO oracle PR-AUC now",round(average_precision(y,o),3),"with device fix",round(average_precision(y,n),3), flush=True)
