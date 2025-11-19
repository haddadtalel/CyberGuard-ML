# CyberGuard ML - Docker Setup

This directory contains Docker configuration files for the CyberGuard ML application, a Streamlit-based cyber attack detection system using machine learning.

## Files Generated

- `Dockerfile` - Docker image configuration for the application
- `docker-compose.yml` - Docker Compose configuration for easy deployment
- `.dockerignore` - Specifies files to exclude from Docker build context

## Quick Start

### Option 1: Using Docker Compose (Recommended)

1. **Build and run the application:**
   ```bash
   docker-compose up --build
   ```

2. **Run in detached mode:**
   ```bash
   docker-compose up -d --build
   ```

3. **Stop the application:**
   ```bash
   docker-compose down
   ```

### Option 2: Using Docker CLI

1. **Build the Docker image:**
   ```bash
   docker build -t cyberguard-ml .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8501:8501 -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models cyberguard-ml
   ```

3. **Run with custom name:**
   ```bash
   docker run -p 8501:8501 --name cyberguard cyberguard-ml
   ```

## Accessing the Application

Once running, open your browser and navigate to:
- Local: http://localhost:8501
- Docker Host: http://YOUR_DOCKER_HOST_IP:8501

## Data and Model Persistence

The Docker Compose setup mounts two directories for persistence:

- `./data` → `/app/data` - For uploaded datasets and data files
- `./models` → `/app/models` - For saved trained models and artifacts

These mounts ensure your data and trained models persist even after container restarts.

## Application Features

The CyberGuard ML application provides:

- **📊 Load Dataset** - Upload and analyze UNSW-NB15 network security datasets
- **🔧 Process Data** - Automated data cleaning, feature engineering, and SMOTE balancing
- **📈 Visualize Data** - Interactive charts and statistics for attack patterns
- **🤖 Train Models** - Train Random Forest, Decision Tree, and XGBoost models
- **📉 Model Performance** - Compare model accuracy, precision, recall, and F1-scores
- **🧪 Test Model** - Upload new data for real-time prediction testing

## Requirements

- Docker Engine 20.10+ or Docker Desktop
- At least 4GB RAM (recommended 8GB+ for ML operations)
- Sufficient disk space for datasets and model storage

## Troubleshooting

### Port Already in Use
If port 8501 is already in use, modify the `docker-compose.yml`:
```yaml
ports:
  - "8502:8501"  # Change 8501 to available port
```

### Memory Issues
If you encounter memory issues during model training, consider:
- Reducing dataset size
- Using fewer models in training
- Allocating more memory to Docker

### Permission Issues (Linux/Mac)
```bash
# Fix permission issues with mounted volumes
sudo chown -R $USER:$USER data models
```

## Environment Variables

You can customize the Streamlit server using environment variables in `docker-compose.yml`:

```yaml
environment:
  - STREAMLIT_SERVER_PORT=8501
  - STREAMLIT_SERVER_ADDRESS=0.0.0.0
  - STREAMLIT_SERVER_HEADLESS=true
  - STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
```

## Development

For development purposes, you can mount your local source code:

```yaml
volumes:
  - .:/app
```

Note: This may impact performance but allows live code changes.

## Production Considerations

For production deployment:

1. **Use a reverse proxy** (nginx, Apache) for SSL termination
2. **Set proper environment variables** for security
3. **Implement user authentication** if required
4. **Consider using a production-grade database** for data storage
5. **Monitor container health** using the included health check

## Support

For issues related to:
- **Docker setup**: Check Docker logs: `docker-compose logs cyberguard-ml`
- **Application issues**: Check Streamlit logs in browser console or container logs
- **Model training**: Ensure sufficient RAM and appropriate dataset size
