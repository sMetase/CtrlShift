
ARG PYTORCH_IMAGE_TAG=latest
FROM pytorch/pytorch:${PYTORCH_IMAGE_TAG}
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace
COPY requirements.txt /workspace/
RUN apt-get update && apt-get install -y \
    git \
    curl \
    vim \
    tmux \
    sudo \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements.txt
    
ARG USERNAME=vscode
RUN useradd -m -s /bin/bash $USERNAME
RUN echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME
USER $USERNAME

CMD ["/bin/bash"]
