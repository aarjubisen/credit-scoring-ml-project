import pandas as pd

def load_data(path):

    data = pd.read_csv(path)

    return data


def preprocess_data(data):

    data = data.dropna()

    X = data[['income','debt','credit_history']]
    y = data['loan_status']

    return X, y