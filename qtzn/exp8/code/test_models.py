from search import Path, json, score
results = {}
for mode in ["GA","PSO","GA-PSO"]:
    h = json.loads(Path(f"output/{mode}.json").read_text())
    z = h[-1][2:]
    results[mode] = score(z,True)
    print(mode, results[mode],z[0],10**z[1],10**z[2])
    print([round(h[i][0]/10.24,2) for i in [0,1,4,9,19,29,39,49]],
          next(i+1 for i,a in enumerate(h) if a[0]==h[-1][0]),h[-1][1]/10.24)
Path("output/test.json").write_text(json.dumps(results))
