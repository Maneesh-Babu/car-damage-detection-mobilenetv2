from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
model = load_model('model.h5')

DAMAGE_CLASSES = ['Целый', 'Битый']
CLEANLINESS_CLASSES = ['Чистый', 'Грязный']

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    
    damage_pred, cleanliness_pred = model.predict(img_array)
    
    damage_result = DAMAGE_CLASSES[np.argmax(damage_pred)]
    cleanliness_result = CLEANLINESS_CLASSES[np.argmax(cleanliness_pred)]
    
    return damage_result, cleanliness_result

@app.route('/', methods=['GET', 'POST'])
def index():
    damage_prediction = None
    cleanliness_prediction = None
    if request.method == 'POST':
        file = request.files['file']
        filepath = os.path.join('static', file.filename)
        file.save(filepath)
        damage_prediction, cleanliness_prediction = predict_image(filepath)
        return render_template('index.html', 
                             damage_prediction=damage_prediction,
                             cleanliness_prediction=cleanliness_prediction,
                             image_path=filepath)
    return render_template('index.html', 
                          damage_prediction=damage_prediction,
                          cleanliness_prediction=cleanliness_prediction)

if __name__ == '__main__':
    app.run(debug=True)