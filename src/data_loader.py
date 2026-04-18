import pandas as pd

def load_data(filepath, is_test=False):
    """
    Loads movie genre data from a text file.
    The file is expected to use ' ::: ' as a separator.
    """
    if is_test:
        columns = ['ID', 'TITLE', 'DESCRIPTION']
    else:
        columns = ['ID', 'TITLE', 'GENRE', 'DESCRIPTION']
        
    try:
        data = pd.read_csv(
            filepath,
            sep=' ::: ',
            engine='python',
            names=columns,
            header=None
        )
        return data
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return pd.DataFrame()
