# You must run `poetry export` before building this

# Hardware variant of the base image: <version>-cuda, <version>-openvino or <version>-cpu (see https://github.com/starwit/sae-cv-base).
# The CI workflows read the base version from this default and only swap the variant suffix.
ARG CV_BASE_TAG=1.0.0-cuda
FROM starwitorg/sae-cv-base:${CV_BASE_TAG}

# The base images have no libGL / libglib, which opencv needs
RUN apt update && apt install --no-install-recommends -y \
    libglib2.0-0 \
    libgl1 \
    libturbojpeg0 \
    git

# Never let ultralytics pip-install a missing backend at runtime (a model format that does not fit the image variant fails instead)
ENV YOLO_AUTOINSTALL=false

# Bundled ultralytics yolov8 weights (all other models have to be mounted or come from a weights image)
ADD "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt" /code/
ADD "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt" /code/

# TODO Normally we would switch to a non-root user here,
# but we have not gotten the Intel GPU access to work with a non-root user yet

WORKDIR /code

COPY requirements.txt ./
RUN pip install -r ./requirements.txt

COPY main.py ./
COPY objectdetector/ ./objectdetector/

CMD [ "python", "main.py" ]
