# =========================================================
# 1️⃣ Base Image: Use official Python runtime
# =========================================================
FROM python:3.12-slim

# =========================================================
# 2️⃣ Set working directory inside the container
# =========================================================
WORKDIR /app

# =========================================================
# 3️⃣ Copy everything from your HW2 folder into the container
# =========================================================
COPY . /app

# =========================================================
# 4️⃣ Install dependencies using uv
# (You can use pip instead, but uv is faster and matches your local env)
# =========================================================
RUN pip install uv
RUN uv sync

# =========================================================
# 5️⃣ Expose the port used by FastAPI
# =========================================================
EXPOSE 8000

# =========================================================
# 6️⃣ Command to start FastAPI
# =========================================================
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
