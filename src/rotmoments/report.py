"""Printed tables."""


def print_batch_table(total_df,isotope_labels):
    """Print the batch table (isotopologues in columns, five per block)."""
    for n,l in enumerate(isotope_labels):
        print(f'{n+1}:  {l}')

    step = 5
    for i in range(len(isotope_labels)//step + 1):
        print("")
        cols = isotope_labels[i*step:i*step+step]
        if len(cols) == 0:
            break
        subdf = total_df[isotope_labels[i*step:i*step+step]]
        subdf.insert(0,'param',total_df['param'])
        subdf.insert(len(subdf.columns),'unit',total_df['unit'])
        first_str = 'param     '
        for j in range(len(cols)):
            s = f'Iso {i*step+j+1}'
            first_str += f'{s: >13} '
        first_str += 'unit'
        print(first_str)
        for row in subdf.itertuples():
            this_row = [f'{row.param: <10}']
            if row.unit == 'MHz':
                this_row += list([ f' {x: >12.4f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'GHz':
                this_row += list([ f' {x: >12.7f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'cm-1':
                this_row += list([ f' {x: >12.9f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'amu':
                this_row += list([ f' {x: >12.6f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'deg':
                this_row += list([ f' {x: >12.5f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'rad':
                this_row += list([ f' {x: >12.7f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'amu A^2':
                this_row += list([ f' {x: >12.6g} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'index':
                this_row += list([ f' {str(x)[1:-1]: >12} ' for x in row[2:2+len(cols)] ])
            elif isinstance(row[2],str):
                this_row += list([ f' {x: >12} ' for x in row[2:2+len(cols)] ])
            else:
                this_row += list([ f' {x: >12.6g} ' for x in row[2:2+len(cols)] ])
            this_row.append(row.unit)
            print("".join(this_row))
