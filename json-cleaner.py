import json

# Opening JSON file
f = open('niabp2.json')

# returns JSON object as 
# a dictionary
data = json.load(f)

# Iterating through the json
count = 0
out = {}
for i in data:
    count += 1
    for j in data[i]:
        if count == 3:                       
            var_name = j['value'][0]['value'][0]
            attrs = {}
            for k in range(1, len(j['attributes']['names']['value'])):
                if j['attributes']['names']['value'][k] == 'dlevels':
                    dlevels = {}
                    names = []
                    for c, var in enumerate( j['value'][k]['attributes']['names']['value']):
                        names.append(var)
                    for c, vals in enumerate( j['value'][k]['value'] ):
                        dlevels[names[c]] = j['value'][k]['value'][c]['value']
                        
                    attrs['dlevels'] = dlevels
                    continue
                attrs[j['attributes']['names']['value'][k]] = j['value'][k]['value']
            out[var_name] = attrs
            
            if not 'sd' in attrs:
                
                pos =  len(j['attributes']['names']['value']) - 1
                state_list = j['value'][pos]['attributes']['dimnames']['value']
                state_list = [l['value'] for l in state_list]
                print(state_list)
                
                out[var_name]['dimnames'] = state_list
                
                dims = j['value'][pos]['attributes']['dim']['value']
                out[var_name]['dim'] = dims


# print('OUTPUT')
# for var in out:
#     print(var)
#     print(out[var])
# print(out)
                
with open('models/niabp2.json', 'w') as fp:
    json.dump(out, fp)


# Closing file
f.close()
