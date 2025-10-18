---

## Reproduce This Project (Docker Setup)

This project is fully containerized using **Docker**, ensuring that it can be rebuilt and run exactly as tested — with no dependency issues or environment differences.

### Requirements
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed on your computer  
  (No need for Python, uv, or any dependencies — Docker handles everything.)

---

### 1. Clone this repository
```bash
git clone https://github.com/jp4589-lang/HW2-CIFAR10-CNN-API.git
cd HW2
```

### 2. Build and run with Docker
```bash
docker build -t hw2-cifar10-api .
docker run -p 8000:80 hw2-cifar10-api
```