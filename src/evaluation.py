from sklearn.metrics import accuracy_score, classification_report

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    print(classification_report(y_test, predictions))


def predict_new_customer(model):

    income = float(input("Enter income: "))
    debt = float(input("Enter debt: "))
    credit_history = int(input("Enter credit history (1=good,0=bad): "))

    data = [[income, debt, credit_history]]

    prediction = model.predict(data)

    if prediction[0] == 1:
        print("Loan Approved")
    else:
        print("Loan Rejected")