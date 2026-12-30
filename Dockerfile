# Checks the published results on any machine, with no GPU and no model downloads.
FROM python:3.12-slim
WORKDIR /drift

# Install libraries first, so changing the code does not reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["python", "check_results.py"]
