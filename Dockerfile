FROM python:3.14-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit ./.streamlit
COPY qyran_core ./qyran_core
COPY data ./data
COPY train.py main.py app.py ./

RUN python train.py

EXPOSE 8000 8501 5000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
