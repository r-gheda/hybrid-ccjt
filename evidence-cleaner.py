import json

DATASET = 'mehra'

f = open('hybrid-data/' + DATASET + '-ev-vars' + '.json')

# returns JSON object as 
# a dictionary
data = json.load(f)
N_QUERIES = len(data['value'])
# var_names = data["attributes"]['names']['value']

out = {row_idx:  data['value'][row_idx]['value'] for row_idx in range(N_QUERIES)}

with open('sample-queries/' + DATASET + '-evidence.json', 'w') as fp:
    json.dump(out, fp)

# Closing file
f.close()