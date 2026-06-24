# app.py
# Servidor web con Flask que carga el modelo del Toyota Corolla y estima el precio.

from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd

# Crear la aplicacion Flask
app = Flask(__name__)

# Cargar el modelo entrenado (pipeline con StandardScaler + RandomForest)
modelo = joblib.load('modelo_toyota.pkl')

# Cargar la lista con el orden correcto de las caracteristicas: Age, KM, Weight, HP, CC
caracteristicas = joblib.load('caracteristicas.pkl')


# Ruta principal: muestra el formulario que esta en templates/index.html
@app.route('/')
def inicio():
    return render_template('index.html')


# Ruta que recibe los datos del formulario y devuelve el precio estimado
@app.route('/predecir', methods=['POST'])
def predecir():
    try:
        # Leer los 5 valores que envia el formulario y convertirlos a numero
        edad = float(request.form['Age'])
        kilometros = float(request.form['KM'])
        peso = float(request.form['Weight'])
        caballos = float(request.form['HP'])
        cilindrada = float(request.form['CC'])

        # Armar un DataFrame de una sola fila usando el mismo orden de columnas del modelo
        fila_de_datos = pd.DataFrame(
            [[edad, kilometros, peso, caballos, cilindrada]],
            columns=caracteristicas
        )

        # Hacer la prediccion (el resultado es un arreglo; tomamos el primer valor)
        prediccion = modelo.predict(fila_de_datos)
        precio_estimado = round(float(prediccion[0]), 2)

        # Devolver el precio como respuesta en formato JSON
        return jsonify({'precio': precio_estimado})

    except Exception as error:
        # Si algo falla (por ejemplo un campo vacio), devolver el mensaje de error
        return jsonify({'error': str(error)}), 400


# Esto solo se usa al ejecutar la app en tu computadora con: python app.py
# En Render NO se usa esta linea, porque ahi arranca gunicorn.
if __name__ == '__main__':
    app.run(debug=True)
