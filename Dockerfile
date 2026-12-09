# Hugging Face Space: builds the API straight from the GitHub repository.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user
RUN git clone --depth 1 https://github.com/Armel-Mahutin/depression-risk-nhanes.git app
WORKDIR /home/user/app
RUN pip install --no-cache-dir -r requirements.txt
USER user
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
