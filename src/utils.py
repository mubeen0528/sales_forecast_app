import joblib

def save_model(model, filename="model/sales_model.pkl"):
    joblib.dump(model, filename)

def load_model(filename="model/sales_model.pkl"):
    return joblib.load(filename)
