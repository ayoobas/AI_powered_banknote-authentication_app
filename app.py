import uvicorn
from fastapi import FastAPI
from model.BankNotes import BankNote
import numpy as np
import pickle 
import pandas as pd
app = FastAPI()

pickle_in = open("model/classifier.pkl", "rb")
classifier = pickle.load(pickle_in)

@app.get('/')
def index():
    return {'message':'Hello, stranger'}

@app.get('/{name}')
def get_name(name: str):
    return {'message': f'Hello, {name}'}

@app.post('/predict')
def predict_species(data:BankNote):
    data = data.dict()
    print(data)
    variance = data['variance']
    skewness = data['skewness']
    curtosis = data['curtosis']
    entropy = data['entropy']
    print(classifier.predict([[variance, skewness, curtosis, entropy]]))
    print("hello")
    prediction = classifier.predict([[variance, skewness, curtosis, entropy]])
    if(prediction[0] >  0.5):
        prediction = "Fake Note"
    else:
        prediction = "Its a Bank note"
    return {
        'prediction':prediction
    }
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port = 8000)



