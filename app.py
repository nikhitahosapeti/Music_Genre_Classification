from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open('knn_music_genre_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
label = pickle.load(open('label_encoder.pkl', 'rb'))

# Music genre mapping
genres = {
    0: 'Rock',
    1: 'Jazz',
    2: 'Hip-Hop',
    3: 'Classical',
    4: 'Pop',
    5: 'Electronic',
    6: 'Country',
    7: 'R&B'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        danceability = float(request.form['danceability'])
        energy = float(request.form['energy'])
        loudness = float(request.form['loudness'])
        speechiness = float(request.form['speechiness'])
        acousticness = float(request.form['acousticness'])
        instrumentalness = float(request.form['instrumentalness'])
        valence = float(request.form['valence'])
        tempo = float(request.form['tempo'])
        liveness = float(request.form['liveness'])
        popularity = float(request.form['popularity'])
        duration_ms = float(request.form['duration_ms'])

        data = [[danceability, energy, loudness, speechiness, acousticness, instrumentalness, valence, tempo, liveness, popularity, duration_ms]]
        prediction_value = model.predict(data)[0]
        
        if isinstance(prediction_value, str):
            genre = prediction_value
        else:
            try:
                genre = genres.get(int(prediction_value), 'Unknown Genre')
            except (ValueError, TypeError):
                genre = str(prediction_value)

        return render_template('index.html', prediction=genre, prediction_value=prediction_value)
    except Exception as e:
        print(f"Error: {str(e)}")
        print(f"Error type: {type(e)}")
        return render_template('index.html', error=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
