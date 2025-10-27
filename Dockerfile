# Dockerfile for Diffusion Fine-tuning Pipeline on RCP
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    unzip \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# Install additional dependencies for RCP
RUN pip install --no-cache-dir \
    ninja \
    packaging \
    wheel

# Install xformers for memory efficiency (if compatible)
RUN pip install --no-cache-dir xformers --index-url https://download.pytorch.org/whl/cu121

# Install flash-attn if available (optional)
RUN pip install --no-cache-dir flash-attn --no-build-isolation || echo "Flash attention not available"

# Create necessary directories
RUN mkdir -p /workspace/data /workspace/models /workspace/outputs /workspace/logs

# Copy project files
COPY . /workspace/

# Set up git (will be configured at runtime with user credentials)
RUN git config --global --add safe.directory /workspace

# Create entrypoint script
RUN echo '#!/bin/bash\n\
# Set up environment from mounted secrets\n\
if [ -f "${HF_API_KEY_FILE_AT}" ]; then\n\
    export HUGGING_FACE_HUB_TOKEN=$(cat "${HF_API_KEY_FILE_AT}")\n\
    huggingface-cli login --token $(cat "${HF_API_KEY_FILE_AT}") --add-to-git-credential\n\
fi\n\
\n\
if [ -f "${WANDB_API_KEY_FILE_AT}" ]; then\n\
    export WANDB_API_KEY=$(cat "${WANDB_API_KEY_FILE_AT}")\n\
    wandb login $(cat "${WANDB_API_KEY_FILE_AT}")\n\
fi\n\
\n\
# Set up git credentials if available\n\
if [ -f "${GITCONFIG_AT}" ]; then\n\
    cp "${GITCONFIG_AT}" ~/.gitconfig\n\
fi\n\
\n\
if [ -f "${GIT_CREDENTIALS_AT}" ]; then\n\
    cp "${GIT_CREDENTIALS_AT}" ~/.git-credentials\n\
fi\n\
\n\
# Set up VSCode server if available\n\
if [ -d "${VSCODE_CONFIG_AT}" ]; then\n\
    mkdir -p ~/.vscode-server\n\
    cp -r "${VSCODE_CONFIG_AT}"/* ~/.vscode-server/ 2>/dev/null || true\n\
fi\n\
\n\
# Change to NAS_HOME if set\n\
if [ -n "${NAS_HOME}" ]; then\n\
    cd "${NAS_HOME}"\n\
fi\n\
\n\
# Execute the passed command\n\
exec "$@"' > /entrypoint.sh

RUN chmod +x /entrypoint.sh

# Set environment for better Python performance
ENV PYTHONPATH=/workspace:$PYTHONPATH
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"

# Expose common ports
EXPOSE 8888 7860 6006

# Set entrypoint
ENTRYPOINT ["/entrypoint.sh"]

# Default command
CMD ["bash"]
