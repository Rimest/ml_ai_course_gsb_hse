from pathlib import Path
import nbformat
book = nbformat.read('solution.ipynb',4)
nbformat.validate(book)
scope={'__name__':'__main__'}
for i,c in enumerate(book.cells):
    if c.cell_type=='code':
        exec(compile(c.source,f'cell-{i}','exec'),scope)
        assert not scope['RETRAIN']
print('Notebook checks passed')
