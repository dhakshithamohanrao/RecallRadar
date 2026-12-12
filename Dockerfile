# The dashboard with its runtime packages only.
#   docker build -t recallradar .
#   docker run --rm -p 8501:8501 recallradar      then open http://localhost:8501
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit .streamlit
COPY data/artifacts data/artifacts
COPY app app
RUN useradd --create-home viewer
USER viewer
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health', timeout=3)"
CMD ["python", "-m", "streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
