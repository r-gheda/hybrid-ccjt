import json

N_PARTIES = 8
DATASET = 'mehra'
OVERLAP = 30

f = open('hybrid-data/' + DATASET + '-' + str(N_PARTIES) + '-' + str(OVERLAP) + 'ov.json')
full_data = json.load(f)


for i in range(1, N_PARTIES+1):
    data = full_data['value'][i-1]['value'][0]
    out = {}

    count = 0
    for var in data['value']:
        if len(var['value']) == 4:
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
        elif len(var['value']) == 11 or len(var['value']) == 8:
            var_name = var['value'][0]['value'][0]
            var_parents = [ parent for parent in var['value'][1]['value'] ]
            var_dparents = [ var_parents[i-1] for i in var['value'][3]['value'] ]
            var_gparents = [ var_parents[i-1] for i in var['value'][4]['value'] ]
            var_dlevels = [ [ state for state in par_state['value'] ] for par_state in var['value'][5]['value'] ]

            var_coeff = var['value'][6]['value']
            var_sd = var['value'][7]['value']
            var_coeff = [ [var_coeff[i] for i in range(j*(len(var_gparents)+1),(j*(len(var_gparents)+1))+len(var_gparents)+1) ] for j in range(len(var_sd)) ]

            for idx, sd in enumerate(var_sd):
                if sd == 0:
                    var_sd[idx] = 0.00001

            var_dict = {}
            var_dict['parents'] = var_parents
            var_dict['dparents'] = var_dparents
            var_dict['gparents'] = var_gparents

            var_dict['dlevels'] = var_dlevels
            var_dict['coeff'] = var_coeff
            var_dict['sd'] = var_sd

            out[var_name] = var_dict
        elif len(var['value']) == 7 or len(var['value']) == 5:

            var_name = var['value'][0]['value'][0]

            if len(var_name) >= 3 and var_name[-2] == ".":
                continue
            var_parents = [child for child in var['value'][1]['value']]
            var_coefficients = [k for k in var['value'][3]['value']]
            var_sd = var['value'][4]['value'][0]
            assert var_sd >= 0

            var_dict = {}
            var_dict['parents'] = var_parents
            var_dict['gparents'] = var_parents
            var_dict['coeff'] = var_coefficients
            var_dict['sd'] = var_sd

            out[var_name] = var_dict
        else:
            raise("error in processing")


    with open('hybrid-models/' + str(N_PARTIES) + '-parties/' + str(OVERLAP) + 'ov/' + DATASET + '-p' + str(i) + '.json', 'w') as fp:
        json.dump(out, fp)

    # Closing file
    f.close()

for BREAKS in [3, 5, 10]:
    for i in range(N_PARTIES):
        if BREAKS == 3:
            data = full_data['value'][N_PARTIES + i]['value'][0]
        elif BREAKS == 5:
            data = full_data['value'][(N_PARTIES * 2) + i]['value'][0]
        else:
            data = full_data['value'][(N_PARTIES * 3) + i]['value'][0]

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

        with open('discretized-models/' + str(N_PARTIES) + '-parties/' + str(OVERLAP) + 'ov/' + DATASET + '-p' + str(i+1) + '-' + str(BREAKS) + '.json', 'w') as fp:
            json.dump(out, fp)

        # Closing file
        f.close()