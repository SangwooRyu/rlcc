FROM continuumio/miniconda3:4.10.3p0

WORKDIR /rlcc/RL_CongestionController

COPY RL_CongestionController/ /rlcc/RL_CongestionController/

RUN apt-get update && apt-get install -y libgl1-mesa-glx cmake libopenmpi-dev python3-dev zlib1g-dev

RUN conda env create -f environment.yml
SHELL ["conda", "run", "-n", "RL", "/bin/bash", "-c"]
RUN pip install -e gymEnv

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "RL", "python", "server.py"]

EXPOSE 9005