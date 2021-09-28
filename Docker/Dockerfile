FROM continuumio/miniconda3:4.10.3p0

WORKDIR /rlcc/RL_CongestionController

COPY RL_CongestionController/ /rlcc/RL_CongestionController/

RUN conda env create -f environment.yml
SHELL ["conda", "run", "-n", "torch", "/bin/bash", "-c"]
RUN pip install -e gymEnv

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "torch", "python", "server_torch.py"]

EXPOSE 9005