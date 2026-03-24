import json

with open('[IDSC]_D4.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('notebook_parsed.py', 'w', encoding='utf-8') as out:
    for i, cell in enumerate(nb['cells']):
        cell_type = cell.get('cell_type', '')
        out.write(f'# --- Cell {i} ({cell_type}) ---\n')
        
        source = cell.get('source', [])
        if isinstance(source, list):
            out.write(''.join(source))
        else:
            out.write(source)
            
        out.write('\n\n')

print('Parsed successfully.')
