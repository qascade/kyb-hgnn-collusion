from common import *
import json, networkx as nx
from collections import Counter, defaultdict
from itertools import combinations
from scipy.stats import binom
from sklearn.metrics import average_precision_score, roc_auc_score

ROLE_SHORT={"borrower_entity_id":"Borrower","dsa_id":"DSA","fv_agent_id":"Field agent","ca_auditor_id":"CA auditor",
"lva_id":"Legal agent","underwriter_id":"Underwriter","approver_id":"Approver","disbursement_ops_id":"Disb. ops",
"guarantor_id":"Guarantor","primary_mule_account_id":"Mule acct","collections_agent_id":"Collections"}
F=df.loc[fit]; yF=y.loc[fit]
p0=yF.mean(); M=10.0; a=M*p0; b=M*(1-p0)
def risk(k,n): return (k+a)/(n+M)
def bh(p):
    p=np.asarray(p); n=len(p); o=np.argsort(p); q=np.empty(n)
    r=p[o]*n/np.arange(1,n+1); r=np.minimum.accumulate(r[::-1])[::-1]; q[o]=np.minimum(r,1); return q

# ---- Level 1: actors (bipartite aggregation)
rows=[]
for c in ROLES:
    g=pd.DataFrame({"a":F[c],"y":yF}).groupby("a")["y"].agg(["size","sum"])
    for act,(n,k) in g.iterrows():
        rows.append(dict(actor=act,role=c,n=int(n),k=int(k)))
A=pd.DataFrame(rows)
A["risk"]=risk(A.k,A.n); A["lift"]=A.risk/p0; A["share"]=A.k/yF.sum()
A["p"]=binom.sf(A.k-1,A.n,p0); A["q"]=bh(A.p)
A["flag"]=(A.q<0.05)&(A.n>=3)
PLANT={"dsa_id":[f"DSA_{i}" for i in range(101,106)],"fv_agent_id":[f"FVA_{i}" for i in range(11,15)],
"ca_auditor_id":[f"CA_{i}" for i in range(1,4)],"lva_id":[f"LVA_{i}" for i in range(1,4)],
"underwriter_id":[f"UW_{i}" for i in range(11,14)],"approver_id":["APPR_1","APPR_2"],
"disbursement_ops_id":["OPS_1","OPS_2"],"guarantor_id":[f"GUAR_{i}" for i in range(1,5)],
"primary_mule_account_id":[f"MULE_{i}" for i in range(1,6)],"collections_agent_id":[f"COLL_{i}" for i in range(1,4)]}
planted={(r,x) for r,l in PLANT.items() for x in l}
A["planted"]=[(r,x) in planted for r,x in zip(A.role,A.actor)]
# full-data (all 10k) counts for planted actors: fraud-exclusive?
full={}
for r,l in PLANT.items():
    for x in l:
        s=y[df[r]==x]; full[x]=(int(len(s)),int(s.sum()))
out={"p0":p0,"n_actors":len(A),"n_tested":int((A.k>0).sum())}
out["flagged"]=A[A.flag].sort_values(["q","k"],ascending=[True,False])[["actor","role","n","k","risk","lift","share","q","planted"]].to_dict("records")
out["planted_recovered"]=int(A[A.flag&A.planted].shape[0]); out["planted_total"]=len(planted)
out["flag_total"]=int(A.flag.sum())
out["planted_full_counts"]=full
out["planted_not_flagged"]=A[A.planted&~A.flag][["actor","role","n","k","risk"]].to_dict("records")

# ---- Level 2: cohorts (pairs, triples across roles)
sets=[[(c,F.at[i,c]) for c in ROLES] for i in fit]
cnt={2:Counter(),3:Counter()}; fr={2:Counter(),3:Counter()}
for s,lab in zip(sets,yF.values):
    for r in (2,3):
        for cmb in combinations(s,r):
            cnt[r][cmb]+=1
            if lab: fr[r][cmb]+=1
arisk={(r,x):v for r,x,v in zip(A.role,A.actor,A.risk)}
coh=[]
for r in (2,3):
    for cmb,n in cnt[r].items():
        if n<3: continue
        k=fr[r][cmb]
        coh.append(dict(size=r,members=" + ".join(x for _,x in cmb),roles=[ro for ro,_ in cmb],n=n,k=k,
            risk=risk(k,n),maxmember=max(arisk[m] for m in cmb)))
C=pd.DataFrame(coh); C["lift"]=C.risk/p0; C["p"]=binom.sf(C.k-1,C.n,p0); C["q"]=bh(C.p)
C["interaction"]=C.risk/C.maxmember
out["n_cohorts"]=len(C); out["n_cohorts_sig"]=int((C.q<0.05).sum())
sig=C[C.q<0.05]
out["cohorts_top"]=sig.sort_values(["k","risk"],ascending=False).head(12)[["size","members","n","k","risk","lift","interaction","q"]].to_dict("records")
out["cohorts_pure"]=int(((sig.k==sig.n)).sum())
out["cohorts_interaction_gt1_2"]=int((sig.interaction>1.2).sum())
out["cohort_interaction_top"]=sig.sort_values("interaction",ascending=False).head(5)[["members","n","k","risk","maxmember","interaction"]].to_dict("records")

# ---- Level 3: actor-actor projection among flagged actors -> collusion networks
flagged={(r,x) for r,x in zip(A[A.flag].role,A[A.flag].actor)}
H=nx.Graph(); H.add_nodes_from(flagged)
ew=Counter()
for s in sets:
    fs=[m for m in s if m in flagged]
    for u,v in combinations(fs,2): ew[(u,v)]+=1
for (u,v),w in ew.items():
    if w>=2: H.add_edge(u,v,weight=w)
nets=[]
for comp in sorted(nx.connected_components(H),key=len,reverse=True):
    comp=set(comp)
    apps=[i for i,s in zip(fit,sets) if any(m in comp for m in s)]
    k=int(y.loc[apps].sum())
    roles=Counter(r for r,_ in comp)
    nets.append(dict(size=len(comp),actors=sorted(x for _,x in comp),roles=dict(roles),apps=len(apps),fraud=k,
        rate=k/len(apps),archetypes=dict(Counter(df.loc[apps][y.loc[apps]==1].fraud_archetype))))
out["networks"]=nets
nx.write_gpickle=None
import pickle; pickle.dump((H,A,flagged),open("H.pkl","wb"))

# Least-risk side: largest actors with zero fit fraud
out["least"]=A[(A.k==0)].sort_values("n",ascending=False).head(5)[["actor","role","n","k","risk"]].to_dict("records")

# ---- Held-out validation: score new applications by fit-only actor risk
def score(idx,roles):
    look={(r,x):v for r,x,v in zip(A.role,A.actor,A.risk) if r in roles}
    return np.array([max(look.get((r,df.at[i,r]),p0) for r in roles) for i in idx])
strict=[r for r in ROLES if r not in("guarantor_id","primary_mule_account_id")]
variants={"All roles (investigation)":ROLES,"Strict (no mule, no guarantor)":strict,
 "Strict minus staff roles":[r for r in strict if r not in("lva_id","approver_id","disbursement_ops_id","collections_agent_id","ca_auditor_id")]}
ev=[]
for name,roles in variants.items():
    sv,st=score(val,roles),score(te,roles)
    yv,yt=y.loc[val].values,y.loc[te].values
    best=None
    for t in np.unique(sv):
        pr=sv>=t; tp=(pr&(yv==1)).sum(); fp=(pr&(yv==0)).sum(); fn=((~pr)&(yv==1)).sum()
        f1=2*tp/(2*tp+fp+fn) if tp else 0
        key=(f1,-pr.sum())
        if best is None or key>best[0]: best=(key,t)
    t=best[1]; pr=st>=t
    tp=int((pr&(yt==1)).sum()); fp=int((pr&(yt==0)).sum()); fn=int(((~pr)&(yt==1)).sum())
    arch=df.loc[te].fraud_archetype.values
    det=Counter(arch[pr&(yt==1)]); tot=Counter(arch[yt==1])
    ev.append(dict(variant=name,val_prauc=average_precision_score(yv,sv),test_prauc=average_precision_score(yt,st),
      test_roc=roc_auc_score(yt,st),tp=tp,fp=fp,fn=fn,prec=tp/max(tp+fp,1),rec=tp/24,f1=2*tp/(2*tp+fp+fn),
      by_arch={k:f"{det.get(k,0)}/{v}" for k,v in tot.items()}))
out["eval"]=ev

# ---- Example risk card: a test collusive app
look_all={(r,x):(v,n,k) for r,x,v,n,k in zip(A.role,A.actor,A.risk,A.n,A.k)}
ex=[i for i in te if df.at[i,"fraud_archetype"]=="Collusive_Ring"][0]
card=[]
for r in ROLES:
    x=df.at[ex,r]; v=look_all.get((r,x))
    card.append(dict(role=r,actor=x,fit_n=v[1] if v else 0,fit_k=v[2] if v else 0,risk=v[0] if v else p0,flag=(r,x) in flagged))
out["card_app"]=df.at[ex,"loan_application_id"]; out["card"]=card
memb=[n for n in nets if any(c["actor"] in n["actors"] and c["flag"] for c in card)]
out["card_net"]=memb[0]["actors"] if memb else None
json.dump(out,open("results.json","w"),indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o))
A.to_csv("actor_risk_fit.csv",index=False); C[C.q<0.05].to_csv("cohorts_sig.csv",index=False)
print("done")
