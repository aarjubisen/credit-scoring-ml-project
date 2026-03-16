from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_model
from src.evaluation import evaluate_model, predict_new_customer

data = load_data("dataset/credit_data.csv")

X, y = preprocess_data(data)

model, X_test, y_test = train_model(X, y)

evaluate_model(model, X_test, y_test)

predict_new_customer(model)