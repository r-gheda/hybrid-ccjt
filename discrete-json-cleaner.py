import json

N_PARTIES = 8
DATASET = 'mehra'
BREAKS = 3
OVERLAP = 10

for i in range(1, N_PARTIES + 1):
    # Opening JSON file
    f = open('hybrid-data/' + DATASET + '-p' + str(i) + '-' + str(N_PARTIES) + '-d' + str(BREAKS) + '.json')

    # returns JSON object as 
    # a dictionary
    data = json.load(f)

    out = {}

    count = 0
    for var in data['value']:
        var_name = var['value'][0]['value'][0]
        if len(var_name) >= 3 and var_name[-2] == ".":
            continue
        var_parents = [child for child in var['value'][1]['value']]
        cpd = [k for k in var['value'][3]['value']]
        var_states = [state for state in [ states['value'] for states in var['value'][3]['attributes']['dimnames']['value']]]

        var_dict = {}
        var_dict['parents'] = var_parents
        var_dict['cpd'] = cpd
        var_dict['state names'] = var_states

        out[var_name] = var_dict

    with open('discretized-models/' + str(N_PARTIES) + '-parties/' + str(OVERLAP) + 'ov/' + DATASET + '-p' + str(i) + '-' + str(BREAKS) + '.json', 'w') as fp:
        json.dump(out, fp)

    # Closing file
    f.close()