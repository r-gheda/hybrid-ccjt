import json

DATASET = 'mehra'

f = open('hybrid-data/' + DATASET + '-imputed' + '.json')

# returns JSON object as 
# a dictionary
data = json.load(f)
N_QUERIES = len(data['attributes']['row.names']['value'])
var_names = data["attributes"]['names']['value']

out = { i: {} for i in range(N_QUERIES)}
for row_idx in range(N_QUERIES):
    for var_idx in range(len(var_names)):
        if data['value'][var_idx]['type'] == 'integer':
            name = var_names[var_idx]
            state_idx = data['value'][var_idx]['value'][row_idx] - 1
            state = data['value'][var_idx]['attributes']['levels']['value'][state_idx]
            
            out[row_idx][name] = state
        else:
            name = var_names[var_idx]
            val = data['value'][var_idx]['value'][row_idx]
            out[row_idx][name] = val
            


with open('sample-queries/' + DATASET + '-imputed.json', 'w') as fp:
    json.dump(out, fp)

# Closing file
f.close()