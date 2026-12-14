import csv
from collections import Counter
from statistics import mean,median
from pilot import CONFIG, OPT, RESULTS, SEEDS
with open(RESULTS / "runs.csv") as f:
    data={(r["name"],int(r["seed"]),r["group"],int(r["gen"])):r for r in csv.DictReader(f)}
for name in OPT:
    print(name)
    def vals(group,t,key):
        return [float(data[name,s,group,t][key]) for s in SEEDS]
    for g in ["B","D","low","high"]:
        for key in ["best","avg","D"]:
            assert vals(g,10,key)==vals("A",10,key)
    for g in CONFIG:
        end=100 if g=="A" else CONFIG[g][1]
        v=vals(g,end,"gap")
        print(g,round(mean(v),2),sum(x<y for x,y in zip(v,vals("A",100,"gap"))))
    for t in [10,20,30,50,70,90,100,150,200,300]:
        print(t,*[round(mean(vals("A",t,key)),3) for key in ("gap","D","stall")])
    for g in ["A","B"]:
        rows=[data[name,s,g,t] for s in SEEDS for t in range(10,100,10)]
        print(g,Counter(r["action"] for r in rows),Counter((float(r["D"])<.15,int(r["stall"])>=20) for r in rows))
        print('stall>=10',sum(int(r["stall"])>=10 for r in rows),'max',max(int(r["stall"]) for r in rows))
with open(RESULTS / "extended.csv") as f:
    data={(r["name"],int(r["seed"]),r["group"],int(r["gen"])):r for r in csv.DictReader(f)}
for name in OPT:
    print(name)
    for g in ["long","medium","B40","new10","new20","new40","D"]:
        end=199 if g=="medium" else 400
        v=vals(g,end,"gap")
        print(g,round(mean(v),2),sum(x<y for x,y in zip(v,vals("long",400,"gap"))),
              Counter(r['action'] for (n,s,h,t),r in data.items() if n==name and h==g and r["action"]!="-"))
    for t in [100,200,300,400]:
        print(t,*[round(mean(vals("long",t,key)),3) for key in ("gap","D","stall")])
with open(RESULTS / "long.csv") as f:
    data={(r["name"],int(r["seed"]),r["group"],int(r["gen"])):r for r in csv.DictReader(f)}
for name in OPT:
    print(name)
    for g in ["fixed","B100","Bstrict","high","D"]:
        for key in ["best","D","avg"]:
            assert vals(g,100,key)==vals("fixed",100,key)
        v=vals(g,1000,"gap")
        print(g,[round(mean(vals(g,t,"gap")),2) for t in (100,400,700,1000)],
              sum(x<y for x,y in zip(v,vals("fixed",1000,"gap"))),
              Counter(r['action'] for (n,s,h,t),r in data.items() if n==name and h==g and r["action"]!="-"))
with open(RESULTS / "static.csv") as f:
    data.update({(r["name"],int(r["seed"]),r["group"],int(r["gen"])):r for r in csv.DictReader(f)})
for name in OPT:
    v=vals("static",1000,"gap")
    assert vals("static",0,"best")==vals("fixed",0,"best")
    print(name, "static",mean(v), "wins vs B100",sum(x<y for x,y in zip(v,vals("B100",1000,"gap"))))
