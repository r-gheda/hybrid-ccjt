import json

for i in range(4):
    data = json.load(open("bak/ecoli70p" + str(i) + ".json"))
    out = {}
    for var in data:
        print(var[:-1])
        out[var[:-1]] = data[var]
        for idx, par in enumerate(out[var[:-1]]['parents']):
            out[var[:-1]]['parents'][idx] = par[:-1]
        
    with open('ecoli70p' + str(i) + '.json', 'w') as fp:
        json.dump(out, fp)
