import warnings; warnings.filterwarnings("ignore")
from hgnn import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
d=torch.load("main_emb.pt",weights_only=False); H=d["h_app"].numpy(); p=d["p"]
E=H/(np.linalg.norm(H,axis=1,keepdims=True)+1e-9)
km=KMeans(n_clusters=8,n_init=10,random_state=0).fit(E[:nF])
yf=y_all[:nF].numpy()
st=pd.DataFrame({"c":km.labels_,"y":yf}).groupby("c")["y"].agg(["size","sum"]); st["rate"]=st["sum"]/st["size"]
rings=st[(st["size"]>=10)&(st.rate>=0.5)].sort_values("size",ascending=False).index.tolist()
names={rings[0]:"Ring A",rings[1]:"Ring B"}
lab=km.predict(E[nF+nV:]); yt=y_all[nF+nV:].numpy(); arch=df.loc[te].fraud_archetype.values
pca=PCA(2,random_state=0).fit(E[:nF]); Z=pca.transform(E[nF+nV:])
fig,ax=plt.subplots(figsize=(6.6,4.9),dpi=220)
cl=yt==0
ax.scatter(Z[cl,0],Z[cl,1],s=6,c="#C9D1DA",label="Clean test applications",lw=0)
cols={"Ring A":"#18324B","Ring B":"#527E84"}
for c,n in names.items():
    m=(lab==c)&(yt==1)
    ax.scatter(Z[m,0],Z[m,1],s=46,c=cols[n],edgecolors="white",lw=0.7,label=f"Fraud attached to {n} ({m.sum()})")
m=(yt==1)&~np.isin(lab,rings)
ax.scatter(Z[m,0],Z[m,1],s=50,marker="x",c="#B5473A",lw=1.6,label=f"Fraud not attached ({m.sum()})")
m=(yt==0)&np.isin(lab,rings)
ax.scatter(Z[m,0],Z[m,1],s=40,facecolors="none",edgecolors="#B5473A",lw=1.2,label=f"Clean attached to a ring ({m.sum()})")
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_xlabel("Embedding PC 1",fontsize=10,color="#566779"); ax.set_ylabel("Embedding PC 2",fontsize=10,color="#566779")
ax.tick_params(labelsize=9,colors="#566779")
ax.legend(fontsize=9.5,frameon=False,loc="upper center",bbox_to_anchor=(0.62,1.0))
plt.tight_layout(); plt.savefig("emb_plot.png",dpi=220)
i=list(te).index(df.index[df.loan_application_id=="APP_100025"][0])
print("card ring:",names.get(lab[i],"none"),"score",p[nF+nV+i])
for c,n in names.items():
    m=lab==c; print(n,{a:int((m&(yt==1)&(arch==a)).sum()) for a in ["Collusive_Ring","Synthetic_Shell","Bust_Out"]},"clean",int((m&(yt==0)).sum()), "fit apps",int(st.loc[c,"size"]))
print("not attached archetypes",[arch[j] for j in range(len(te)) if yt[j]==1 and lab[j] not in rings])
