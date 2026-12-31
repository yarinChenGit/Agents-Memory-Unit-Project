"""why did the lists get worse, and the examples: IDEA main test, chosen settings, from the saved lists"""
import json, glob, csv, numpy as np
from collections import Counter, defaultdict
from hybrid_memory.ideas import harness as h, step3_search as s3, step3_learn as l
d=l.real(); w=d.w; J,T,R=l.teach(d); X=l.learned(d,R,("main","second"))
res=json.load(open("results/ideas/step3/try2/learn_result.json"))
s0=w.S0("per_conversation"); snn=w.snn("per_conversation"); base=w.base("per_conversation")
G=d.group
def tops(name,test):
    ch=res[test][name]["chosen"]; v=l.Asked(d,l.WORDING[test]); out={}; own={}
    for c in (0,1,2):
        lab,opt=ch[str(c)].rsplit(", ",1); lists=X[name][lab][test]; o=opt if opt=="x1" else ("R",2)
        m=v.merged("per_conversation",{k:lists[k] for k in lists},o)
        for (s,q) in m:
            if d.conv[q]==c: out[s,q]=m[s,q]; own[s,q]=lists[s,q]
    return out,own
new,own=tops("IDEA","main")
r=w.recall(new).mean(0); r0=w.recall(s0).mean(0); print("IDEA main",r.mean().round(4),r0.mean().round(4),"gain",(r-r0).mean().round(4))
kind=Counter(); 
for (s,q),t in new.items():
    rw=R["IDEA"][G[q]]
    pos=Counter(); neg=Counter()
    for (ss,p),x in rw.items():
        if ss==s and G[p]!=G[q] and d.conv[p]==d.conv[q]:
            for c,y in x.items(): (pos if y>0 else neg)[c]+=1
    a,b=set(t[:20]),set(s0[s,q][:20])
    for c in w.gold[q]&(b-a): kind["lost right: had -1 from others" if neg[c] and not pos[c] else "lost right: had +1 and -1" if neg[c] else "lost right: had +1 only" if pos[c] else "lost right: never rewarded"]+=1
    for c in w.gold[q]&(a-b): kind["new right: had +1 from others" if pos[c] else "new right: without +1"]+=1
    for c in a-b-w.gold[q]: kind["wrong chunk came in: had +1 from others" if pos[c] else "wrong chunk came in: without +1"]+=1
print({k:round(v/3,1) for k,v in kind.items()})
# how many chunks get +1 / -1 in one memory
for s in (1,):
    for g in (0,):
        x=R["IDEA"][g]; print("group 0, seed 1:", Counter((d.conv[q],y) for (ss,q),z in x.items() if ss==s and G[q]!=g for y in z.values()))
# right chunks found by a rewrite: does the teacher see them as better than the rest?
z0,zr,n=[],[],0
for (s,q),x in J["IDEA"].items():
    miss=w.gold[q]-set(s0[s,q][:20])
    for i,c in enumerate(x["ids"]):
        if c in miss:
            n+=1; z0.append(x["z"][0][i]); zr.append(np.sort(x["z"][1:,i])[-2] if len(x["z"])>2 else -9)
print("missing right chunks in the judged sets",n/3,"z original: median",np.round(np.median(z0),2),"over 2.6:",sum(v>2.6 for v in z0)/3,"second best rewrite: median",np.round(np.median(zr),2),"over 2.6:",sum(v>2.6 for v in zr)/3)
tx=lambda c:w.ds.chunks[c]["text"][:150].replace("\n"," ")
rows=sorted(((r[i]-r0[i],q) for i,q in enumerate(w.qs)))
for name,some in (("worse",rows[:6]),("better",rows[::-1][:6])):
    print("==",name)
    for g,q in some:
        ch=sorted({c for s in (1,2,3) for c in w.gold[q]&(set(s0[s,q][:20])^set(new[s,q][:20]))})
        print(q,round(g,2),w.text(q),"|",[(c,"S0 place",[s0[s,q].index(c)+1 if c in s0[s,q] else None for s in (1,2,3)],"IDEA place",[new[s,q].index(c)+1 if c in new[s,q] else None for s in (1,2,3)],tx(c)) for c in ch])
