import numpy as np
import pandas as pd
import pickle 
import sklearn
import gradio as gr


with open('diabetes.pkl', 'rb') as f:
    model = pickle.load(f)


def predict_diabetes (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
       BMI, DiabetesPedigreeFunction, Age):
    
    input_df = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
       BMI, DiabetesPedigreeFunction, Age]],
       
       columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
       'BMI', 'DiabetesPedigreeFunction', 'Age'])
    

    predicted = model.predict(input_df)[0]

    return f'Disease : {"Yes" if predicted == 1 else "No"}'


inputs = [
    gr.Number(label='Pregnancies'),
    gr.Number(label='Glucose'),
    gr.Number(label='BloodPressure'),
    gr.Number(label='SkinThickness'),
    gr.Number(label='Insulin'),
    gr.Number(label='BMI'),
    gr.Number(label='DiabetesPedigreeFunction'),
    gr.Number(label='Age')
]


app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs='text',
    title='Diabetes Prediction'
)

app.launch(share=True)