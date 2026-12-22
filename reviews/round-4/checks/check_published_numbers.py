import json,re
D=json.load(open("evidence/seed9001_s0.50_n5000/outlier_second_stage.json")); O=json.load(open("evidence/seed9001_s0.50_n5000/second_stage.json"))
C={(c["family"],c["condition"]):c for c in D["cells"]}
N={"account takeover":"ato","card testing":"card_testing","review ring":"review_ring","fake-review ring":"review_ring","scraping":"scraping","promo abuse":"promo_abuse","template operator":"template_operator"}
M={"LLM":"llm:v2","LLM v2":"llm:v2","LLM v1":"llm:v1","IsolationForest":"iforest_mean","squared z":"squared_z","squared z-scores":"squared_z","rules":"rules:all","`gb+sim`":"more-stage-1","random":"random"}
bad=0; n=0
def eq(where,text,want):
    global bad,n
    n+=1
    if text.strip().replace("-0.000","0.000")!=want.replace("-0.000","0.000"): bad+=1; print("BAD",where,repr(text),"want",repr(want))
ci=lambda e,c:f"{e:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
def tables(t):
    out=[];cur=[]
    for l in t.splitlines()+[""]:
        if l.strip().startswith("|"): cur.append([x.strip() for x in l.strip().strip("|").split("|")])
        elif cur: out.append(cur); cur=[]
    return out
F=open("docs/FINDINGS.md").read(); a=F.index("- **Outlier scores as second stages"); f=F[a:F.index("**How these numbers came about",a)]
T=tables(f); print(len(T),"tables in FINDINGS")
cnt=lambda x:str(round(x)) if abs(x-round(x))<1e-6 else f"{x:.1f}"
seen=0
for i,t in enumerate(T):
    h=t[0]; rows=t[2:]
    if "LLM minus" in h:
        for r in rows:
            p=C[N[r[0]],"heldout"]["budgets"]["50"]["pairs"][f"llm:v2 - {M[r[1]]}"]; o=p["overlap"]
            for g,w in zip(r[2:],[ci(p["diff"],p["ci95"]),cnt(o["first_only"]),cnt(o["second_only"])]): eq(r[:2],g,w)
    elif h[1]=="model's top 50":
        cond="heldout" if seen==0 else "in_family"; seen+=1
        for r in rows:
            c=C[N[r[0]],cond]; eq(r[0],r[1],ci(c["stage1_recall"],c["stage1_recall_ci95"]))
            for k,g in zip(h[2:],r[2:]): s=c["budgets"]["50"]["stage2"][M[k]]; eq((r[0],cond,k),g,ci(s["added_recall"],s["added_recall_ci95"]))
    elif h[1]=="score":
        for r in rows:
            nm,cd=r[0].split(", "); p=C[N[nm],"heldout" if cd=="held out" else "in_family"]["budgets"]["50"]["pairs"][f"llm:v2 - {M[r[1]]}"]; o=p["overlap"]
            for g,w in zip(r[2:],[ci(p["diff"],p["ci95"])]+[cnt(o[x]) for x in ("stage1","both","first_only","second_only","neither")]): eq(r[:2],g,w)
    elif "minus rules" in h[1]:
        for r in rows:
            nm,cd=r[0].split(", "); P=C[N[nm],"heldout" if cd=="held out" else "in_family"]["budgets"]["50"]["pairs"]
            for k,g in zip(("iforest_mean","squared_z"),r[1:]): p=P[f"{k} - rules:all"]; eq((r[0],k),g,ci(p["diff"],p["ci95"]))
    elif h[0]=="random state":
        b="50" if "f50" not in globals() else "100"; f50=1
        for r in rows:
            for k,g in zip(h[1:],r[1:]): s=C[N[k],"heldout"]["budgets"][b]["stage2"][f"iforest:{r[0]}"]; eq((r[0],b,k),g,ci(s["added_recall"],s["added_recall_ci95"]))
    else:
        for r in rows:
            nm,cd=r[0].split(", "); c=C[N[nm],"heldout" if cd=="held out" else "in_family"]
            for k,g in zip(h[1:],r[1:]): s=c["budgets"]["100"]["stage2"][M[k]]; eq((r[0],100,k),g,ci(s["added_recall"],s["added_recall_ci95"]))
R=open("README.md").read(); r0=R[R.index("After these results we fixed"):R.index("Limits: synthetic data")]
t1,t2=tables(r0)
for r in t1[2:]:
    c=C[N[r[0]],"heldout"]; s=c["budgets"]["50"]["stage2"]
    for g,w in zip(r[1:],[c["stage1_recall"]]+[s[k]["added_recall"] for k in ("llm:v2","iforest_mean","squared_z","rules:all")]): eq(("README",r[0]),g,f"{100*w:.0f}%")
for r in t2[2:]:
    p=C[N[r[0]],"heldout"]["budgets"]["50"]["pairs"][f"llm:v2 - {M[r[1]]}"]; o=p["overlap"]
    for g,w in zip(r[2:],[f"{100*p['diff']:.1f} ({100*p['ci95'][0]:.1f} to {100*p['ci95'][1]:.1f})",cnt(o["first_only"]),cnt(o["second_only"])]): eq(("README",r[:2]),g,w)
fl=lambda s:re.sub(r"\s+"," ",s.replace("> ",""))
P=fl(open("PREREGISTRATION.md").read()); RR=fl(R)
intro=P[P.index("After these results we fixed"):P.index("the model never trained on.",P.index("After these results we fixed"))+27].replace("[COMMIT]","88a4ba1")
fixed=[intro]+D["primary"]["ato"]["sentences"]+D["primary"]["card_testing"]["sentences"]+["This is one synthetic data set. The LLM's results on it were already known when we set the rule for this comparison.","Claude wrote the data generator and also acted as the reviewer, so the LLM may have had that knowledge too."]
for s in fixed:
    n+=1
    if RR.count(fl(s))!=1: bad+=1; print("BAD fixed text",RR.count(fl(s)),s[:80])
if "gets there without that knowledge" in RR: bad+=1; print("BAD old sentence still there")
# in-family single forests and old against new
for (fam,cd),c in C.items():
    if cd=="in_family":
        for b in ("50","100"):
            for i in range(5):
                s=c["budgets"][b]["stage2"][f"iforest:{i}"]; v=ci(s["added_recall"],s["added_recall_ci95"])
                if v!="0.000 [0.000, 0.000]": print("  in-family forest",fam,b,i,v)
for o in O["cells"]:
    c=C[o["family"],o["condition"]]
    for k in ("stage1_recall","stage1_recall_ci95","stage1_boundary_tie"):
        if o[k]!=c[k]: print("  changed",o["family"],o["condition"],k)
    for k,v in o["stage2"].items():
        if v!=c["budgets"]["50"]["stage2"][k]: print("  changed",o["family"],o["condition"],k,v["added_recall"],v["added_recall_ci95"],v["stage2_precision"],"->",c["budgets"]["50"]["stage2"][k]["added_recall"],c["budgets"]["50"]["stage2"][k]["stage2_precision"])
print("ties",sum(c["stage1_boundary_tie"] for c in D["cells"]),"|",n,"checks,",bad,"bad")
