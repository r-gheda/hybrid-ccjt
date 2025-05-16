import json

# Opening JSON file
f = open('niab.json')

# returns JSON object as 
# a dictionary
data = json.load(f)

out = {}

count = 0
for var in data['value']:
    var_name = var['value'][0]['value'][0]
    var_parents = [child for child in var['value'][1]['value']]
    var_coefficients = [k for k in var['value'][3]['value']]
    var_sd = var['value'][6]['value'][0]
    assert var_sd >= 0
    
    var_dict = {}
    var_dict['parents'] = var_parents
    var_dict['coefficients'] = var_coefficients
    var_dict['sd'] = var_sd
    
    out[var_name] = var_dict
               
with open('models/niab.json', 'w') as fp:
    json.dump(out, fp)


# Closing file
f.close()