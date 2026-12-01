# API de predicción de ventas

API hecha con FastAPI que usa un modelo de regresión lineal (scikit-learn) para estimar las ventas a partir de la cantidad de clientes.

## Archivos

- `main.py`: la API.
- `entrenar.py`: entrena el modelo y genera `modelo_ventas.pkl`.
- `modelo_ventas.pkl`: modelo entrenado que carga la API.
- `requirements.txt`: dependencias.
- `render.yaml` y `.python-version`: configuración para desplegar en Render.

## Ejecutar en local

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python entrenar.py
uvicorn main:app --reload
```

Abrir http://127.0.0.1:8000/docs para probar la API.

## Endpoints

- `GET /`: comprueba que la API está funcionando.
- `POST /predecir`: recibe `{"clientes": 12}` y responde `{"clientes": 12, "ventas_estimadas": 350000.0}`.

## Desplegar en Render

1. Entrar a https://dashboard.render.com y elegir **New > Blueprint**.
2. Conectar este repositorio. Render lee `render.yaml` y crea el servicio.

O crear un **Web Service** a mano con:

- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Si se cambia el código de `entrenar.py`, hay que volver a ejecutarlo y subir el nuevo `modelo_ventas.pkl`.
