FROM pytorch/pytorch:latest

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# torch-geometric/torch-scatter are no longer used (see cf_recommender/model.py)

COPY . .

EXPOSE 8888

# Set JUPYTER_TOKEN in the environment; empty means no token (only safe
# because compose binds the port to 127.0.0.1).
CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=${JUPYTER_TOKEN:-}"]