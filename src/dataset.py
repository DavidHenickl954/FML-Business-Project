from preprocessing import (
    load_data,
    remove_duplicates,
    replace_unknowns,
)

def load_clean_dataset(path):

    df = load_data(path)

    df = remove_duplicates(df)

    df = replace_unknowns(df)

    return df
