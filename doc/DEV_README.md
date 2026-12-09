# Build & Development of object detector package
This section contains all information about how to build & run object detector for development purposes

## Inference pipeline

The stage runs as a pipeline of threads (read, decode, inference, output) connected by bounded queues, so the GPU works
on one batch while the CPU decodes the next one and serializes the previous one. The diagram shows the threads, the
queues and where the bottlenecks are. It is an editable draw.io SVG, so you can open it directly in draw.io / diagrams.net.

![Inference pipeline](inference_pipeline.drawio.svg)

## Docker

The image is built in three hardware variants (`cuda`, `openvino`, `cpu`) from the same [Dockerfile](../Dockerfile), see
[image variants](../README.md#image-variants). The build arg `CV_BASE_TAG` picks the base image
[sae-cv-base](https://github.com/starwit/sae-cv-base); its default in the Dockerfile (`<version>-cuda`) is the only place
the base version is set, the CI workflows and `docker_build.sh` only swap the variant suffix.

You can use [docker_build.sh](../docker_build.sh) to build an image for local testing (needs Poetry with `poetry-plugin-export`):
```bash
./docker_build.sh            # cuda -> starwitorg/sae-object-detector:local-cuda
./docker_build.sh openvino   # -> starwitorg/sae-object-detector:local-openvino
./docker_build.sh cpu        # -> starwitorg/sae-object-detector:local-cpu
```
which is the same as
```bash
poetry export -o requirements.txt --without-hashes
docker build --build-arg CV_BASE_TAG=1.0.0-openvino -t starwitorg/sae-object-detector:local-openvino .
```

Once built you can run the image locally like so:
```bash
# CPU (any variant)
docker run -it --rm -v $(pwd)/settings.yaml:/code/settings.yaml starwitorg/sae-object-detector:local-cpu
# Nvidia GPU (device `cuda`, needs the NVIDIA Container Toolkit)
docker run -it --rm --gpus all -v $(pwd)/settings.yaml:/code/settings.yaml starwitorg/sae-object-detector:local-cuda
# Intel GPU (device `intel:gpu`, OpenVINO model)
docker run -it --rm --device /dev/dri -v $(pwd)/settings.yaml:/code/settings.yaml starwitorg/sae-object-detector:local-openvino
```
Please note, that you should provide a settings.yaml that configures application to your needs. See [template](../settings.template.yaml) for how to do that.
