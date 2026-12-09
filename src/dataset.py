from src.preprocessing import (
    load_data,
    remove_duplicates,
    replace_unknowns,
    encode_income,
)

def load_clean_dataset(path):

    df = load_data(path)

    df = remove_duplicates(df)

    df = replace_unknowns(df)

    return df

def load_clean_dataset_binary(path):

    df = load_data(path)

    df = remove_duplicates(df)

    df = replace_unknowns(df)

    df = encode_income(df)

    return df
