from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)
model = pickle.load(open('gradientboost.pkl', 'rb'))
encoders = pickle.load(open('encoders.pkl', 'rb'))

@app.route('/')
def home():
    result = ''
    return render_template('index.html',**locals())

@app.route('/predict', methods=['POST'])
def predict():
    input_data = {
        'job_title': request.form['job_title'],
        'experience_years': float(request.form['experience_years']),
        'education_level': request.form['education_level'],
        'skills_count': int(request.form['skills_count']),
        'industry': request.form['industry'],
        'company_size': request.form['company_size'],
        'location': request.form['location'],
        'remote_work': request.form['remote_work'],
        'certifications': int(request.form['certifications'])
    }

    cat_cols = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
    for col in cat_cols:
        input_data[col] = encoders[col].transform([input_data[col]])[0]

    feature_order = ['job_title', 'experience_years', 'education_level','skills_count', 'industry', 'company_size','location', 'remote_work', 'certifications']
    input_df = pd.DataFrame([input_data])[feature_order]
    
    prediction = model.predict(input_df)[0]
    result = f'Prediksi Gajimu: ${prediction}'
    
    return render_template('index.html',**locals())

if __name__ == '__main__':
    app.run(debug=True)