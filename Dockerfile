# Use the official lightweight Python image.
FROM python:3.11-slim

# Set a working directory inside the container
WORKDIR /app

# Install system dependencies (if any) – none required for this project

# Copy only the requirements first to leverage Docker cache
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . ./

# Expose the port the FastAPI app runs on
EXPOSE 8000

# Default command runs the FastAPI server
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
