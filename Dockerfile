FROM python:3.12-slim

WORKDIR /app
COPY bridge/ /app/bridge/

ENV GUFO_URL=http://host.docker.internal:8080 \
    GUFO_MODEL=qwen4-35b-a3b \
    GUFO_ADAPTER_NAME=stellar-decider-v2-qwen4-35b-a3b-f16.gguf \
    GUFO_ADAPTER_SCALE=0.75 \
    CALIBRATION_FILE=/app/bridge/calibration.example.json \
    MAX_IN_FLIGHT=1 \
    BRIDGE_HOST=0.0.0.0 \
    PORT=8096

EXPOSE 8096
CMD ["python", "/app/bridge/gufo_systemone_bridge.py", "--multi-question"]
