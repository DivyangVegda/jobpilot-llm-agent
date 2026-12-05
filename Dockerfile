FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m jobpilot.cli seed --n 600
EXPOSE 8000
CMD ["uvicorn", "jobpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
