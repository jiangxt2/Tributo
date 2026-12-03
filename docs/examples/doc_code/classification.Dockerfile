ARG BASE_IMAGE=rayproject/ray:2.59.0-py312@sha256:0ffca209fb4c984d648db550b8dbe7879bdba3bbb5d96ee5894843cf6ac12eb5
FROM scratch AS wheelhouse
FROM ${BASE_IMAGE}

USER root
RUN python -m venv /opt/tributo/.venv && chown -R 1000:100 /opt/tributo
USER 1000:100
ENV PATH="/opt/tributo/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RAY_TRAIN_V2_ENABLED=1

ARG PIP_NO_INDEX=0
ARG PIP_FIND_LINKS
RUN --mount=from=wheelhouse,target=/opt/wheelhouse,ro \
    --mount=type=cache,target=/home/ray/.cache/pip,uid=1000,gid=100 \
    python -m pip install "tributo[xgboost-cpu]==2.0.0" "ray==2.59.0" "xgboost-cpu==3.3.0" && \
    python -m pip check
WORKDIR /home/ray
